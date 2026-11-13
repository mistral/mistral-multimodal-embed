"""Contrastral gradio demo — text→image/video retrieval + image classification.

Two tabs:
  1. Retrieval: a gallery of all pre-loaded images and videos (disk order);
     typing a query and pressing Search sorts the whole gallery by cosine
     similarity, Reset restores the disk order.
  2. Classification: zero-shot city classification — every example image and
     video that portrays one of the cities, scored against "a photo from {}".

Model source: CONTRASTRAL_MODEL env var — a local path to the self-contained
HF package (default) or an HF model id.

Run locally:  uv run python app.py   (then open http://localhost:7860)
"""

import json
import logging
import os
import time
from pathlib import Path

import cv2

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"  # disable gradio telemetry

import gradio as gr
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

# ----------------------------------------------------------------- demo data
# City classifier: score each image against one prompt per city.
CITIES = ["Paris", "Stockholm", "New York", "London", "Bologna"]
CITY_PROMPT = "a photo from {}"

ASSETS = Path(__file__).resolve().parent / "assets"
MODEL_PATH = os.environ.get(
    "CONTRASTRAL_MODEL",
    # TODO: replace with "mistralai/Contrastral" before publishing
    "/mnt/vast/shared/umberto.tomasini/model_soup_finalmix_13k_26k_050_050/model_soup_finalmix_13k_26k_050_050",
)

NUM_FRAMES = 16
VIDEO_SIZE = 224
MAX_TEXT_TOKENS = 512

logger = logging.getLogger("contrastral")

torch.set_grad_enabled(False)  # inference-only, like the notebook


# ----------------------------------------------------------------- model


class Encoder:
    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        logger.info("loading model %s on %s (%s)", MODEL_PATH, self.device, self.dtype)
        t0 = time.perf_counter()
        self.model = (
            AutoModel.from_pretrained(
                MODEL_PATH, trust_remote_code=True, dtype=self.dtype
            )
            .eval()
            .to(self.device)
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH, trust_remote_code=True
        )
        self.image_processor = AutoImageProcessor.from_pretrained(
            MODEL_PATH, trust_remote_code=True
        )
        self.video_processor = AutoImageProcessor.from_pretrained(
            MODEL_PATH, trust_remote_code=True, size=VIDEO_SIZE
        )
        logger.info("model loaded in %.1fs", time.perf_counter() - t0)

    def embed_texts(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        tok = self.tokenizer(
            texts,
            padding=True,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_TEXT_TOKENS,
        )
        with torch.inference_mode():
            feats = self.model.get_text_features(
                tok.input_ids.to(self.device),
                tok.attention_mask.to(self.device),
                normalize=normalize,
            )
        return feats.float().cpu().numpy()

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        px = self.image_processor(images)["pixel_values"]
        px = [p.to(device=self.device, dtype=self.dtype) for p in px]
        with torch.inference_mode():
            return self.model.get_image_features(px).float().cpu().numpy()

    def embed_video(self, path: Path) -> np.ndarray:
        cap = cv2.VideoCapture(str(path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idx = np.linspace(0, max(n - 1, 0), NUM_FRAMES).round().astype(int).tolist()
        frames = []
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, bgr = cap.read()
            assert ok, f"could not decode frame {i} of {path}"
            frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        cap.release()
        px = self.video_processor(frames)["pixel_values"]
        video = torch.stack(px).to(device=self.device, dtype=self.dtype)
        with torch.inference_mode():
            return self.model.get_video_features([video]).float().cpu().numpy()[0]


# ----------------------------------------------------------------- demo data

manifest = json.loads((ASSETS / "manifest.json").read_text())
EXAMPLE_QUERIES = manifest["queries"]
IMAGE_FILES = [ASSETS / m["file"] for m in manifest["images"]]
VIDEO_FILES = [ASSETS / m["file"] for m in manifest["videos"]]
_CLS_EXAMPLES = manifest.get("classification_examples", {})
EXAMPLE_IMAGES = [str(ASSETS / f) for f in _CLS_EXAMPLES.get("images", [])]
EXAMPLE_VIDEOS = [str(ASSETS / f) for f in _CLS_EXAMPLES.get("videos", [])]

enc: Encoder | None = None
index: dict | None = None


def get_encoder() -> Encoder:
    global enc
    if enc is None:
        enc = Encoder()
    return enc


def get_index() -> dict:
    """Embed the pre-loaded assets once, then serve retrieval queries from RAM."""
    global index
    if index is not None:
        return index
    e = get_encoder()
    logger.info("building asset index: %d images, %d videos", len(IMAGE_FILES), len(VIDEO_FILES))
    t0 = time.perf_counter()
    image_embs = e.embed_images([Image.open(p).convert("RGB") for p in IMAGE_FILES])
    video_embs = np.stack([e.embed_video(p) for p in VIDEO_FILES])
    index = {"images": image_embs, "videos": video_embs}
    logger.info("asset index built in %.1fs", time.perf_counter() - t0)
    return index


# ----------------------------------------------------------------- tab 1: retrieval


ALL_FILES = IMAGE_FILES + VIDEO_FILES  # disk order: images, then videos, alphabetical


def default_gallery() -> list:
    """All assets in disk order, no query."""
    return [(str(f), f.name) for f in ALL_FILES]


def retrieve(query: str) -> list:
    """All assets, sorted by cosine similarity to the query."""
    if not query.strip():
        gr.Warning("Type a query or pick an example first.")
        return default_gallery()
    t0 = time.perf_counter()
    idx = get_index()
    q = get_encoder().embed_texts([query])[0]
    scores = np.concatenate([idx["images"] @ q, idx["videos"] @ q])
    order = np.argsort(-scores)
    logger.info(
        "retrieve %r in %.0fms (top: %s %.3f)",
        query, (time.perf_counter() - t0) * 1000, ALL_FILES[order[0]].name, scores[order[0]],
    )
    return [
        (str(ALL_FILES[r]), f"{ALL_FILES[r].name} — {scores[r]:.3f}") for r in order
    ]


def reset_gallery() -> tuple[str, list]:
    """Clear the query and restore the disk-order gallery."""
    return "", default_gallery()


# ----------------------------------------------------------------- tab 2: classification


def city_embeddings() -> np.ndarray:
    e = get_encoder()
    return e.embed_texts([CITY_PROMPT.format(city) for city in CITIES])


_CITY_EMBS: np.ndarray | None = None


def classify(image: str | None, video: str | None) -> dict[str, float]:
    global _CITY_EMBS
    if image is None and video is None:
        gr.Warning("Upload or pick an example image or video first.")
        return {}
    e = get_encoder()
    if _CITY_EMBS is None:
        _CITY_EMBS = city_embeddings()
    t0 = time.perf_counter()
    if video is not None:
        emb = e.embed_video(Path(video))
        source = Path(video).name
    else:
        img = (
            Image.fromarray(image.astype(np.uint8)).convert("RGB")
            if isinstance(image, np.ndarray)
            else Image.open(image).convert("RGB")
        )
        emb = e.embed_images([img])[0]
        source = Path(image).name
    logit_scale = float(e.model.logit_scale.float().exp())
    logits = logit_scale * (_CITY_EMBS @ emb)
    probs = np.exp(logits - logits.max())
    probs = probs / probs.sum()
    top = int(np.argmax(probs))
    logger.info(
        "classify %s in %.0fms (top: %s %.1f%%)",
        source, (time.perf_counter() - t0) * 1000, CITIES[top], 100 * probs[top],
    )
    return {CITIES[i]: float(probs[i]) for i in np.argsort(-probs)}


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
            with gr.Row():
                with gr.Column():
                    image_in = gr.Image(type="filepath", label="Image")
                    if EXAMPLE_IMAGES:
                        gr.Examples(EXAMPLE_IMAGES, inputs=image_in, cache_examples=False)
                with gr.Column():
                    video_in = gr.Video(label="…or a video")
                    if EXAMPLE_VIDEOS:
                        gr.Examples(EXAMPLE_VIDEOS, inputs=video_in, cache_examples=False)
            cls_btn = gr.Button("Classify", variant="primary")
            label_out = gr.Label(num_top_classes=len(CITIES), label="City")
            cls_btn.click(classify, inputs=[image_in, video_in], outputs=label_out)
    return demo


if __name__ == "__main__":
    logging.basicConfig(
        level=os.environ.get("CONTRASTRAL_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    build_ui().launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("GRADIO_PORT", "7860")),
        show_error=True,
    )
