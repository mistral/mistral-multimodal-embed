"""Contrastral gradio demo - text->image/video retrieval + image classification.

Two tabs:
  1. Retrieval: a gallery of all pre-loaded images and videos (disk order);
     typing a query and pressing Search sorts the whole gallery by cosine
     similarity, Reset restores the disk order.
  2. Classification: zero-shot city classification - example images are
     scored against "a photo from {}".

Run locally:  uv run python app.py   (then open http://localhost:7860)
"""

import getpass
import hashlib
import json
import logging
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoTokenizer,
    BaseImageProcessor,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

logger = logging.getLogger("contrastral")


# ----------------------------------------------------------------- demo data

CITIES = ["Paris", "Stockholm", "New York", "London", "Bologna", "Rome", "Barcelona", "Madrid", "Copenhagen"]
CITY_PROMPT = "a photo from {}"

ASSETS = Path(__file__).resolve().parent / "assets"
EMB_CACHE_DIR = Path("/tmp/contrastral") / getpass.getuser()
# TODO: switch back to "mistralai/Contrastral" once the model is public
MODEL_PATH = "/mnt/vast/shared/umberto.tomasini/model_soup_finalmix_13k_26k_050_050/model_soup_finalmix_13k_26k_050_050"

NUM_FRAMES = 16
VIDEO_SIZE = 224
MAX_TEXT_TOKENS = 512

manifest = json.loads((ASSETS / "manifest.json").read_text())
EXAMPLE_QUERIES = manifest["queries"]
IMAGE_FILES = [ASSETS / m["file"] for m in manifest["images"]]
VIDEO_FILES = [ASSETS / m["file"] for m in manifest["videos"]]
_cls_examples = manifest["classification_examples"]
EXAMPLE_IMAGES = [str(ASSETS / f) for f in _cls_examples["images"]]
ALL_FILES = IMAGE_FILES + VIDEO_FILES  # disk order: images, then videos, alphabetical


# ----------------------------------------------------------------- model


@dataclass(frozen=True)
class Model:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    image_processor: BaseImageProcessor
    video_processor: BaseImageProcessor
    device: str
    dtype: torch.dtype
    logit_scale: float


@cache
def load_model() -> Model:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    logger.info("loading model %s on %s (%s)", MODEL_PATH, device, dtype)
    t0 = time.perf_counter()
    model = AutoModel.from_pretrained(MODEL_PATH, trust_remote_code=True, dtype=dtype).eval().to(device)
    m = Model(
        model=model,
        tokenizer=AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True),
        image_processor=AutoImageProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True),
        video_processor=AutoImageProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True, size=VIDEO_SIZE),
        device=device,
        dtype=dtype,
        logit_scale=model.logit_scale.float().exp().item(),
    )
    logger.info("model loaded in %.1fs", time.perf_counter() - t0)
    return m


@torch.inference_mode()
def embed_texts(texts: Sequence[str], normalize: bool = True) -> torch.Tensor:
    m = load_model()
    tok = m.tokenizer(
        texts,  # type: ignore
        padding=True,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_TEXT_TOKENS,
    )
    feats = m.model.get_text_features(
        tok.input_ids.to(m.device),
        tok.attention_mask.to(m.device),
        normalize=normalize,
    )  # type: ignore
    return feats.float()


def read_image(path: str | Path) -> Image.Image:
    with open(path, "rb") as f:
        return Image.open(f).convert("RGB")


def read_frames(path: str | Path) -> list[Image.Image]:
    cap = cv2.VideoCapture(str(path))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n <= 0:
            raise RuntimeError(f"could not read frame count of {path}")
        idx = np.linspace(0, n - 1, NUM_FRAMES).round().astype(int).tolist()
        frames = []
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f"could not decode frame {i} of {path}")
            frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        return frames
    finally:
        cap.release()


@torch.inference_mode()
def embed_images(paths: Sequence[str | Path]) -> torch.Tensor:
    m = load_model()
    images = [read_image(p) for p in paths]
    px = m.image_processor(images)["pixel_values"]
    px = [p.to(device=m.device, dtype=m.dtype) for p in px]
    return m.model.get_image_features(px).float()  # type: ignore


@torch.inference_mode()
def embed_videos(paths: Sequence[str | Path]) -> torch.Tensor:
    m = load_model()
    videos = []
    for path in paths:
        frames = read_frames(path)
        px = m.video_processor(frames)["pixel_values"]
        videos.append(torch.stack(px).to(device=m.device, dtype=m.dtype))
    return m.model.get_video_features(videos).float()  # type: ignore


# ----------------------------------------------------------------- caches


def embed_asset_cached(path: Path) -> torch.Tensor:
    """Embed one asset, reusing a disk cache when the bytes, model and
    preprocessing all match (so switching MODEL_PATH invalidates it)."""
    key = hashlib.sha1(path.read_bytes() + MODEL_PATH.encode() + f"|{NUM_FRAMES}|{VIDEO_SIZE}".encode()).hexdigest()
    cache_file = EMB_CACHE_DIR / f"{key}.pt"
    if cache_file.exists():
        logger.info("embedding loaded from disk: %s", path.name)
        return torch.load(cache_file, map_location="cpu", weights_only=True)
    logger.info("embedding computed: %s", path.name)
    emb = embed_videos([path])[0] if path.suffix == ".mp4" else embed_images([path])[0]
    EMB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_file = cache_file.with_suffix(".tmp")
    torch.save(emb.cpu(), tmp_file)
    os.replace(tmp_file, cache_file)
    return emb


@cache
def embed_assets() -> torch.Tensor:
    """Embeddings of every asset, images then videos, in disk order."""
    logger.info("building asset index: %d images, %d videos", len(IMAGE_FILES), len(VIDEO_FILES))
    t0 = time.perf_counter()
    index = torch.stack([embed_asset_cached(f) for f in ALL_FILES])
    index = index.to("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("asset index built in %.1fs", time.perf_counter() - t0)
    return index


@cache
def embed_cities() -> torch.Tensor:
    return embed_texts([CITY_PROMPT.format(city) for city in CITIES])


# ----------------------------------------------------------------- tab 1: retrieval


def default_gallery() -> list[tuple[str, str]]:
    """All assets in disk order, no query."""
    return [(str(f), f.stem) for f in ALL_FILES]


def retrieve(query: str) -> list[tuple[str, str]]:
    """All assets, sorted by cosine similarity to the query."""
    if not query.strip():
        gr.Warning("Type a query or pick an example first.")
        return default_gallery()
    t0 = time.perf_counter()
    cos = embed_texts([query])[0] @ embed_assets().T
    order = torch.argsort(cos, descending=True)
    logger.info(
        "retrieve %r in %.0fms (top: %s %.3f)",
        query,
        (time.perf_counter() - t0) * 1000,
        ALL_FILES[order[0]].name,
        cos[order[0]].item(),
    )
    return [(str(ALL_FILES[j]), f"{ALL_FILES[j].stem} - {cos[j].item():.3f}") for j in order.tolist()]


def reset_gallery() -> tuple[str, list[tuple[str, str]]]:
    """Clear the query and restore the disk-order gallery."""
    return "", default_gallery()


# ----------------------------------------------------------------- tab 2: classification


def classify(image: str | None) -> dict[str, float]:
    if image is None:
        gr.Warning("Upload or pick an example image first.")
        return {}
    t0 = time.perf_counter()
    source = Path(image).name
    emb = embed_images([image])[0]
    cos = emb @ embed_cities().T
    probs = torch.softmax(cos * load_model().logit_scale, dim=-1)
    top = int(torch.argmax(probs))
    logger.info(
        "classify %s in %.0fms (top: %s %.1f%%)",
        source,
        (time.perf_counter() - t0) * 1000,
        CITIES[top],
        100 * probs[top].item(),
    )
    order = torch.argsort(probs, descending=True)
    return {CITIES[i]: probs[i].item() for i in order.tolist()}


# ----------------------------------------------------------------- ui


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Contrastral demo") as demo:
        gr.Markdown(
            "# Contrastral - one embedding space for text, images and videos\n"
            "A video-text-image contrastive dual encoder: all inputs map to a shared, "
            "L2-normalized 1024-d space, so a dot product is a cosine similarity."
        )
        with gr.Tab("Text -> image / video retrieval"):
            gr.Markdown(
                "**Text -> image/video retrieval**: the query is embedded and the "
                "gallery is sorted by cosine similarity. "
                f"The gallery contains {len(IMAGE_FILES)} images and {len(VIDEO_FILES)} videos, "
                "if a concept is genuinely missing, the retrieval order will be meaningless. "
                "First search can be slow: we load the model and embed all images and videos. "
            )
            query = gr.Textbox(label="Search", placeholder="Describe what you are looking for...")
            gr.Examples(EXAMPLE_QUERIES, inputs=query, label="Example queries")
            with gr.Row():
                btn = gr.Button("Search", variant="primary")
                reset_btn = gr.Button("Reset")
            results = gr.Gallery(value=default_gallery(), columns=6, height=560, show_label=False)
            btn.click(retrieve, inputs=query, outputs=results)
            query.submit(retrieve, inputs=query, outputs=results)
            reset_btn.click(reset_gallery, outputs=[query, results])
        with gr.Tab("City classification"):
            gr.Markdown(
                "**City classification**: the image embedding is scored against one text "
                f"embedding per city, rendered as `{CITY_PROMPT.format('...')}`.\n\n"
                "Zero-shot - no training involved. First run can be slow."
            )
            with gr.Row():
                with gr.Column():
                    image_in = gr.Image(type="filepath", label="Image")
                with gr.Column():
                    cls_btn = gr.Button("Classify", variant="primary")
                    label_out = gr.Label(num_top_classes=len(CITIES), label="City")
            gr.Examples(EXAMPLE_IMAGES, inputs=image_in, label="Examples")
            cls_btn.click(classify, inputs=image_in, outputs=label_out)
    return demo


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    build_ui().launch(show_error=True)
