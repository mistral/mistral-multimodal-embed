"""Contrastral gradio demo — text→image/video retrieval + image classification.

Two tabs:
  1. Retrieval: a gallery of all pre-loaded images and videos (disk order);
     typing a query and pressing Search sorts the whole gallery by cosine
     similarity, Reset restores the disk order.
  2. Classification: zero-shot city classification — every example image and
     video that portrays one of the cities, scored against "a photo from {}".

Run locally:  uv run python app.py   (then open http://localhost:7860)
"""

import json
import logging
import os
import time
from collections.abc import Sequence
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

logger = logging.getLogger("contrastral")

torch.set_grad_enabled(False)

# ----------------------------------------------------------------- demo data

CITIES = ["Paris", "Stockholm", "New York", "London", "Bologna",
          "Rome", "Barcelona", "Madrid", "Copenhagen"]
CITY_PROMPT = "a photo from {}"

ASSETS = Path(__file__).resolve().parent / "assets"
# TODO: switch back to "mistralai/Contrastral" once the model is public
MODEL_PATH = "/mnt/vast/shared/umberto.tomasini/model_soup_finalmix_13k_26k_050_050/model_soup_finalmix_13k_26k_050_050"

NUM_FRAMES = 16
VIDEO_SIZE = 224
MAX_TEXT_TOKENS = 512


# ----------------------------------------------------------------- model

model = None
tokenizer = None
image_processor = None
video_processor = None
device = None
dtype = None
logit_scale = None


def load_model() -> None:
    global model, tokenizer, image_processor, video_processor, device, dtype, logit_scale
    if model is not None:
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    logger.info("loading model %s on %s (%s)", MODEL_PATH, device, dtype)
    t0 = time.perf_counter()
    model = (
        AutoModel.from_pretrained(MODEL_PATH, trust_remote_code=True, dtype=dtype)
        .eval()
        .to(device)
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    image_processor = AutoImageProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
    video_processor = AutoImageProcessor.from_pretrained(
        MODEL_PATH, trust_remote_code=True, size=VIDEO_SIZE
    )
    logit_scale = model.logit_scale.float().exp().item()
    logger.info("model loaded in %.1fs", time.perf_counter() - t0)


def embed_texts(texts: Sequence[str], normalize: bool = True) -> torch.Tensor:
    load_model()
    tok = tokenizer(
        texts, padding=True, return_tensors="pt", truncation=True, max_length=MAX_TEXT_TOKENS
    )
    feats = model.get_text_features(
        tok.input_ids.to(device), tok.attention_mask.to(device), normalize=normalize
    )
    return feats.float()


def read_image(path: str | Path) -> Image.Image:
    with open(path, "rb") as f:
        return Image.open(f).convert("RGB")


def read_frames(path: str | Path) -> list[Image.Image]:
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert n > 0, f"could not read frame count of {path}"
    idx = np.linspace(0, n - 1, NUM_FRAMES).round().astype(int).tolist()
    frames = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, bgr = cap.read()
        assert ok, f"could not decode frame {i} of {path}"
        frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    cap.release()
    return frames


def embed_images(paths: Sequence[str | Path]) -> torch.Tensor:
    load_model()
    images = [read_image(p) for p in paths]
    px = image_processor(images)["pixel_values"]
    px = [p.to(device=device, dtype=dtype) for p in px]
    return model.get_image_features(px).float()


def embed_videos(paths: Sequence[str | Path]) -> torch.Tensor:
    load_model()
    videos = []
    for path in paths:
        frames = read_frames(path)
        px = video_processor(frames)["pixel_values"]
        videos.append(torch.stack(px).to(device=device, dtype=dtype))
    return model.get_video_features(videos).float()


# ----------------------------------------------------------------- demo data

manifest = json.loads((ASSETS / "manifest.json").read_text())
EXAMPLE_QUERIES = manifest["queries"]
IMAGE_FILES = [ASSETS / m["file"] for m in manifest["images"]]
VIDEO_FILES = [ASSETS / m["file"] for m in manifest["videos"]]
_CLS_EXAMPLES = manifest["classification_examples"]
EXAMPLE_FILES = [str(ASSETS / f) for f in _CLS_EXAMPLES["images"] + _CLS_EXAMPLES["videos"]]

ALL_FILES = IMAGE_FILES + VIDEO_FILES  # disk order: images, then videos, alphabetical

_image_video_embs: torch.Tensor | None = None


def get_index() -> torch.Tensor:
    global _image_video_embs
    if _image_video_embs is not None:
        return _image_video_embs
    logger.info("building asset index: %d images, %d videos", len(IMAGE_FILES), len(VIDEO_FILES))
    t0 = time.perf_counter()
    image_embs = embed_images(IMAGE_FILES)
    video_embs = embed_videos(VIDEO_FILES)
    _image_video_embs = torch.cat([image_embs, video_embs], dim=0)
    logger.info("asset index built in %.1fs", time.perf_counter() - t0)
    return _image_video_embs


# ----------------------------------------------------------------- tab 1: retrieval


def default_gallery() -> list:
    """All assets in disk order, no query."""
    return [(str(f), f.name) for f in ALL_FILES]


def retrieve(query: str) -> list:
    """All assets, sorted by cosine similarity to the query."""
    if not query.strip():
        gr.Warning("Type a query or pick an example first.")
        return default_gallery()
    t0 = time.perf_counter()
    txt_emb = embed_texts([query])[0]
    cos = txt_emb @ get_index().T
    order = torch.argsort(cos, descending=True)
    logger.info(
        "retrieve %r in %.0fms (top: %s %.3f)",
        query, (time.perf_counter() - t0) * 1000,
        ALL_FILES[order[0]].name, cos[order[0]].item(),
    )
    return [
        (str(ALL_FILES[j]), f"{ALL_FILES[j].name} — {cos[j].item():.3f}") for j in order
    ]


def reset_gallery() -> tuple[str, list]:
    """Clear the query and restore the disk-order gallery."""
    return "", default_gallery()


# ----------------------------------------------------------------- tab 2: classification

_city_embs: torch.Tensor | None = None


def classify(file: str | None) -> dict[str, float]:
    global _city_embs
    if file is None:
        gr.Warning("Upload or pick an example image or video first.")
        return {}
    if _city_embs is None:
        _city_embs = embed_texts([CITY_PROMPT.format(city) for city in CITIES])
    t0 = time.perf_counter()
    source = Path(file).name
    if source.lower().endswith(".mp4"):
        emb = embed_videos([file])[0]
    else:
        emb = embed_images([file])[0]
    cos = _city_embs @ emb
    probs = torch.softmax(cos * logit_scale, dim=-1)
    top = int(torch.argmax(probs))
    logger.info(
        "classify %s in %.0fms (top: %s %.1f%%)",
        source, (time.perf_counter() - t0) * 1000, CITIES[top], 100 * probs[top].item(),
    )
    order = torch.argsort(probs, descending=True)
    return {CITIES[i]: probs[i].item() for i in order.tolist()}


# ----------------------------------------------------------------- ui


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Contrastral demo") as demo:
        gr.Markdown(
            "# Contrastral — one embedding space for text, images and videos\n"
            "A video–text–image contrastive dual encoder: all inputs map to a shared, "
            "L2-normalized 1024-d space, so a dot product is a cosine similarity."
        )
        with gr.Tab("Text → image / video retrieval"):
            query = gr.Textbox(
                label="Search", placeholder="Describe what you are looking for…"
            )
            gr.Examples(EXAMPLE_QUERIES, inputs=query, label="Example queries")
            with gr.Row():
                btn = gr.Button("Search", variant="primary")
                reset_btn = gr.Button("Reset")
            results = gr.Gallery(
                value=default_gallery(),
                columns=6,
                height=560,
                label="images and videos",
                show_label=False,
            )
            btn.click(retrieve, inputs=query, outputs=results)
            reset_btn.click(reset_gallery, outputs=[query, results])
        with gr.Tab("Image classification"):
            gr.Markdown(
                "Zero-shot **city classification**: the image embedding is scored against one text "
                f"embedding per city, rendered as `{CITY_PROMPT.format('…')}`. No training involved — "
                "just cosine similarity in the shared text/image space."
            )
            file_in = gr.File(file_types=["image", "video"], label="Image or video")
            gr.Examples(EXAMPLE_FILES, inputs=file_in, label="Examples")
            cls_btn = gr.Button("Classify", variant="primary")
            label_out = gr.Label(num_top_classes=len(CITIES), label="City")
            cls_btn.click(classify, inputs=file_in, outputs=label_out)
    return demo


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    build_ui().launch(server_name="0.0.0.0", show_error=True)
