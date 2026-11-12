"""Contrastral gradio demo — text→image/video retrieval + image classification.

Two tabs:
  1. Retrieval: text queries against 7 pre-loaded images and 3 pre-loaded
     videos (<=10s), ranked by cosine similarity.
  2. Classification: zero-shot image classification over 10 text categories
     using CLIP-style prompt ensembling (average unnormalized text embeddings
     per class, L2-normalize once).

Model source: CONTRASTRAL_MODEL env var — an HF model id
(default "mistralai/Contrastral") or a local path to the self-contained
HF package.

Run locally:  uv run python app.py   (then open http://localhost:7860)
"""

import json
import os
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image
# ----------------------------------------------------------------- demo data
# CLIP ImageNet-style prompt ensemble (see the model README: average the
# unnormalized text embeddings per class, then L2-normalize once)
CLASSIFICATION_CATEGORIES = [
    "a person cooking",
    "a dog",
    "clouds in the sky",
    "a person dancing",
    "someone swimming",
    "a beach",
    "a city skyline",
    "a mountain",
    "a person playing a musical instrument",
    "a garden with flowers",
]

TEMPLATES = [
    "a bad photo of {}",
    "a photo of many {}",
    "a sculpture of {}",
    "a photo of the hard to see {}",
    "a bright photo of {}",
    "a photo of {}",
    "a cropped photo of {}",
    "a photo of a large {}",
    "a photo of a small {}",
    "a drawing of {}",
    "a photo of the clean {}",
    "a close-up photo of {}",
    "a black and white photo of {}",
    "a plastic {}",
    "a photo of the cool {}",
    "a low resolution photo of {}",
    "a photo of the small {}",
    "itap of {}",
    "a photo of the large {}",
    "a jpeg corrupted photo of {}",
    "a blurry photo of {}",
    "a good photo of {}",
    "a rendition of {}",
    "a photo of the nice {}",
    "a photo of a {}",
    "a photo of a nice {}",
    "a photo of the weird {}",
    "a dark photo of {}",
    "a photo of the {}",
    "a photo of one {}",
    "a close-up photo of the {}",
    "a tattoo of {}",
    "a photo of a clean {}",
    "a photo of a dirty {}",
    "a cropped photo of a {}",
    "a sticker of {}",
    "a bright photo of a {}",
    "a pixelated photo of {}",
    "a sketch of {}",
    "a photo of a cool {}",
]
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

ASSETS = Path(__file__).resolve().parent / "assets"
MODEL_PATH = os.environ.get("CONTRASTRAL_MODEL", "mistralai/Contrastral")

NUM_FRAMES = 16
VIDEO_SIZE = 224
MAX_TEXT_TOKENS = 512


# ----------------------------------------------------------------- model


class Encoder:
    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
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
        print(f"[demo] model loaded on {self.device}", flush=True)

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
PRELOADED_QUERIES = manifest["queries"]
IMAGE_FILES = [ASSETS / m["file"] for m in manifest["images"]]
VIDEO_FILES = [ASSETS / m["file"] for m in manifest["videos"]]
EXAMPLE_IMAGES = [str(ASSETS / m["file"]) for m in manifest["images"][:3]]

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
    image_embs = e.embed_images([Image.open(p).convert("RGB") for p in IMAGE_FILES])
    video_embs = np.stack([e.embed_video(p) for p in VIDEO_FILES])
    index = {"images": image_embs, "videos": video_embs}
    print("[demo] asset index built", flush=True)
    return index


# ----------------------------------------------------------------- tab 1: retrieval


def retrieve(query: str) -> tuple[list, list]:
    idx = get_index()
    q = get_encoder().embed_texts([query])[0]
    img_scores = idx["images"] @ q
    vid_scores = idx["videos"] @ q
    img_rank = np.argsort(-img_scores)
    vid_rank = np.argsort(-vid_scores)
    images = [(str(IMAGE_FILES[r]), f"score {img_scores[r]:.3f}") for r in img_rank]
    videos = [(str(VIDEO_FILES[r]), f"score {vid_scores[r]:.3f}") for r in vid_rank]
    return images, videos


# ----------------------------------------------------------------- tab 2: classification


def class_embeddings() -> np.ndarray:
    e = get_encoder()
    prompts = [t.format(cat) for cat in CLASSIFICATION_CATEGORIES for t in TEMPLATES]
    raw = e.embed_texts(prompts, normalize=False)
    averaged = raw.reshape(len(CLASSIFICATION_CATEGORIES), len(TEMPLATES), -1).mean(
        axis=1
    )
    return averaged / np.linalg.norm(averaged, axis=1, keepdims=True)


_CLASS_EMBS: np.ndarray | None = None


def classify(image: str) -> dict[str, float]:
    global _CLASS_EMBS
    if image is None:
        gr.Warning("Upload or pick an example image first.")
        return {}
    e = get_encoder()
    if _CLASS_EMBS is None:
        _CLASS_EMBS = class_embeddings()
    img = (
        Image.fromarray(image.astype(np.uint8)).convert("RGB")
        if isinstance(image, np.ndarray)
        else Image.open(image).convert("RGB")
    )
    emb = e.embed_images([img])[0]
    logit_scale = float(e.model.logit_scale.float().exp())
    logits = logit_scale * (_CLASS_EMBS @ emb)
    probs = np.exp(logits - logits.max())
    probs = probs / probs.sum()
    return {CLASSIFICATION_CATEGORIES[i]: float(probs[i]) for i in np.argsort(-probs)}


# ----------------------------------------------------------------- ui


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Contrastral demo") as demo:
        gr.Markdown(
            "# Contrastral — one embedding space for text, images and videos\n"
            "A video–text–image contrastive dual encoder: all inputs map to a shared, "
            "L2-normalized 1024-d space, so a dot product is a cosine similarity."
        )
        with gr.Tab("Text → image / video retrieval"):
            query = gr.Dropdown(
                choices=PRELOADED_QUERIES,
                value=PRELOADED_QUERIES[0],
                label="Query (pick a pre-loaded one or type your own)",
                allow_custom_value=True,
            )
            btn = gr.Button("Search", variant="primary")
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Images")
                    img_gallery = gr.Gallery(
                        columns=4, height=320, label="ranked images"
                    )
                with gr.Column():
                    gr.Markdown("### Videos")
                    vid_gallery = gr.Gallery(
                        columns=3, height=320, label="ranked videos"
                    )
            btn.click(retrieve, inputs=query, outputs=[img_gallery, vid_gallery])
            query.change(retrieve, inputs=query, outputs=[img_gallery, vid_gallery])
        with gr.Tab("Image classification"):
            gr.Markdown(
                "Zero-shot classification with **CLIP-style prompt ensembling**: each of the "
                f"{len(CLASSIFICATION_CATEGORIES)} categories is rendered with "
                f'{len(TEMPLATES)} prompt templates ("a photo of a …", "a drawing of a …", …). '
                "The unnormalized text embeddings are averaged per class and L2-normalized once, "
                "then compared to the image embedding."
            )
            with gr.Row():
                with gr.Column():
                    image_in = gr.Image(type="filepath", label="Image")
                    gr.Examples(EXAMPLE_IMAGES, inputs=image_in, cache_examples=False)
                    cls_btn = gr.Button("Classify", variant="primary")
                with gr.Column():
                    label_out = gr.Label(num_top_classes=10, label="Categories")
            cls_btn.click(classify, inputs=image_in, outputs=label_out)
        demo.load(
            lambda: retrieve(PRELOADED_QUERIES[0]), outputs=[img_gallery, vid_gallery]
        )
    return demo


if __name__ == "__main__":
    build_ui().launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("GRADIO_PORT", "7860")),
        show_error=True,
    )
