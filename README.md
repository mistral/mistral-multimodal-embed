# Contrastral: Image, Video, and Multilingual Text Embedder

📄 [Paper](https://arxiv.org/abs/TODO) | 📝 [Blog post](https://mistral.ai/news/TODO) |
🤗 [Hugging Face](https://huggingface.co/mistralai/Contrastral) |
💻 [GitHub](https://github.com/mistralai/contrastral)

<p align="center">
  <img src="assets/pull_figure.png" alt="Contrastral pull figure" width="800">
</p>

Contrastral is a 1.24B-parameter open-weight dual encoder that embeds **images, videos and multilingual
text** into one shared 1,024-dimensional space. Matching text and visuals lie close together, so the same
embeddings serve text-to-image and text-to-video search (and the reverse), visual search with an image or video as
the query, zero-shot image and video classification, and dataset curation such as deduplication and filtering of mismatched pairs.

- **Native resolution and aspect ratio.** The vision transformer reads each image at its own size, and
  accuracy stays stable from 224 to 1036 px.
- **Video.** A lightweight spatio-temporal encoder attends jointly to the patch tokens of all frames
  (16 frames per clip in training and evaluation).
- **Long, multilingual text.** The text tower has a 131k-entry multilingual tokenizer and no fixed context
  limit.
- **Compact and fast.** 1.24B parameters in total. Videos add only a 4-layer encoder on top of the
  per-frame vision transformer, so large image and video collections can be indexed on a single NVIDIA H100.

The weights, tokenizer, image processor and inference code are on
[Hugging Face](https://huggingface.co/mistralai/Contrastral) as a self-contained package. The
[GitHub repository](https://github.com/mistralai/contrastral) adds a Gradio demo, an example notebook and the
example media used below.

## Results

We compared Contrastral with 13 open-weight encoders up to 4B parameters, plus Qwen3-VL-Embedding-8B as a
larger reference, under one zero-shot protocol: 37 benchmarks (6 image retrieval, 18 image classification,
5 video retrieval, 8 video classification), each model evaluated at 224, 336, 672 and 1036 px with three
input transforms, keeping its best score per dataset (best over resolutions and transforms). Retrieval is R@1 averaged over both directions;
classification is top-1 accuracy.

Among models up to 4B parameters, Contrastral is the best image and video
retriever and ranks second on image and video classification, behind models 1.7–2× its size.

| Model | Params | Image retrieval | Image classification | Video retrieval | Video classification |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Contrastral** | 1.24B | **80.2** | <u>79.2</u> | **64.0** | <u>57.0</u> |
| PE-Core-L | 0.67B | 67.9 | 78.8 | 55.4 | 52.5 |
| PE-Core-G | 2.42B | 71.0 | **81.6** | 60.9 | 55.1 |
| MetaCLIP 2-H | 1.86B | 74.0 | 76.2 | 46.0 | 48.1 |
| MetaCLIP 2-bigG | 3.63B | 75.5 | 79.1 | 46.6 | 49.7 |
| SigLIP2-So400m | 1.14B | 73.1 | 77.9 | 46.7 | 49.3 |
| SigLIP2-g | 1.87B | 73.4 | 78.4 | 47.4 | 50.0 |
| TIPSv2-L | 0.49B | 60.1 | 67.4 | 43.6 | 39.2 |
| TIPSv2-g | 1.53B | 61.9 | 69.3 | 47.4 | 41.0 |
| VideoPrism-LvT-L | 0.58B | – | – | 58.6 | 51.5 |
| EmbeddingGemma 2 | 0.44B | 75.8 | 69.0 | 61.0 | 49.9 |
| C-RADIOv4-So400m | 1.15B | 75.1 | 76.1 | 46.4 | 46.8 |
| C-RADIOv4-H | 1.37B | 75.6 | 77.3 | 47.5 | 47.6 |
| Qwen3-VL-Embedding-2B | 2.13B | <u>77.5</u> | 69.5 | <u>61.9</u> | **57.8** |
| *Qwen3-VL-Embedding-8B (reference)* | *8.14B* | *82.7* | *72.9* | *66.2* | *61.7* |

Bold: best, underlined: second best among models up to 4B parameters. Qwen3-VL-Embedding and EmbeddingGemma 2 use task-tuned
instructions. Per-benchmark results, the evaluation protocol and the throughput measurements are in the
paper.

**Focused evaluations:**

- **Long captions.** On a long-caption retrieval suite (DOCCI, ActivityNet Captions, PVD and DiDeMo),
  Contrastral has the highest mean R@1 among models up to 4B parameters (71.2, vs 69.8 for
  Qwen3-VL-Embedding-2B and 69.7 for EmbeddingGemma 2).
- **Multilingual retrieval.** On XM3600 (36 languages), Contrastral reaches 59.7 R@1 over all languages, the
  best among models up to 4B parameters, and 59.7 on the 35 non-English languages vs 57.8 in English.
- **Resolution robustness.** Contrastral stays accurate from 224 to 1036 px. Averaged over each task group,
  image retrieval stays between 78.2 and 80.0 R@1, image classification between 77.6 and 78.6 top-1, video
  retrieval between 62.9 and 63.8 R@1, and video classification between 54.7 and 56.9 top-1. Other models
  lose accuracy significantly at high or low resolutions: for example, PE-Core-L and MetaCLIP 2-H drop by
  about 20 points in image classification at 1036 px, and EmbeddingGemma 2 by about 14 points at 224 px.

## Installation

The model needs Python 3.11 or newer:

```bash
pip install torch torchvision "transformers>=4.57" pillow opencv-python
```

The package has been tested with transformers 4.57, 5.8, 5.18 and 5.23, on CPU (float32) and on NVIDIA GPU
(bfloat16). A GPU is recommended for videos.

To run the demos of the [GitHub repository](https://github.com/mistralai/contrastral), use
[uv](https://docs.astral.sh/uv/) (Python 3.13 or newer) from the repository root:

```bash
uv sync --extra cpu     # CPU-only torch
uv sync --extra cu130   # CUDA 13.0 torch
```

The torch build is selected by the `cpu` or `cu130` extra (see `[tool.uv.sources]` in `pyproject.toml`).
For other accelerators, follow the [uv PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/).

## Quick start

The model code ships with the weights and loads with `trust_remote_code=True`. The example files are in
`assets/`, in both the GitHub and the Hugging Face repository; run the snippets from the repository root, or
replace them with your own files. The snippets below run in order as one script.

```python
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

model_id = "mistralai/Contrastral"  # or a local copy of the Hugging Face repository
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32

model = AutoModel.from_pretrained(model_id, trust_remote_code=True, dtype=dtype).eval().to(device)
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
processor = AutoImageProcessor.from_pretrained(model_id, trust_remote_code=True)

# --- text ---
texts = ["iconic windmill", "a gothic cathedral", "a statue in a sunny square"]
tok = tokenizer(texts, padding=True, return_tensors="pt")
with torch.inference_mode():
    text_features = model.get_text_features(tok.input_ids.to(device), tok.attention_mask.to(device))

# --- images ---
images = [
    Image.open("assets/images/image_00.jpg").convert("RGB"),
    Image.open("assets/images/image_01.jpg").convert("RGB"),
]
pixel_values = [p.to(device=device, dtype=dtype) for p in processor(images)["pixel_values"]]
with torch.inference_mode():
    image_features = model.get_image_features(pixel_values)

print(image_features @ text_features.T)  # (num_images, num_texts) cosine similarities
```

Images keep their aspect ratio by default, so each image can have a different shape and the processor returns
a list. All returned features are L2-normalized 1,024-dimensional float32 tensors, so a dot product is a cosine
similarity.

### Videos

A video is embedded from 16 evenly spaced frames, here decoded with OpenCV and encoded at 224 px:

```python
def read_frames(path: str, num_frames: int = 16) -> list[Image.Image]:
    capture = cv2.VideoCapture(path)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    assert frame_count > 0, f"could not read the frame count of {path}"
    frames = []
    for index in np.linspace(0, frame_count - 1, num_frames).round().astype(int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, bgr = capture.read()
        assert ok, f"could not decode frame {index} of {path}"
        frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    capture.release()
    return frames


video_processor = AutoImageProcessor.from_pretrained(model_id, trust_remote_code=True, size=224)
frames = video_processor(read_frames("assets/videos/video_02.mp4"))["pixel_values"]
video = torch.stack(frames).to(device=device, dtype=dtype)  # (16, 3, H, W)
with torch.inference_mode():
    video_features = model.get_video_features([video])  # (1, 1024)

print(video_features @ text_features.T)  # (num_videos, num_texts)
```

Frame order matters. `get_video_features` accepts either a `(B, T, 3, H, W)` tensor or a list of
`(T, 3, H, W)` clips; use a list when your videos have different frame counts or sizes. The processor also
accepts decoded uint8 frame tensors, for example from [torchcodec](https://github.com/pytorch/torchcodec),
whose frame seeking is more exact than OpenCV's for some codecs and variable-frame-rate videos.

## Going further

### Zero-shot classification

Describe each class with several prompt templates. Average the **unnormalized** text embeddings of each class,
then L2-normalize once:

```python
classes = ["a windmill", "a cathedral", "a statue"]
templates = ["a photo of {}", "a video of {}"]
prompts = tokenizer([t.format(c) for c in classes for t in templates], padding=True, return_tensors="pt")
with torch.inference_mode():
    raw = model.get_text_features(
        prompts.input_ids.to(device), prompts.attention_mask.to(device), normalize=False
    )
averaged = raw.reshape(len(classes), len(templates), -1).mean(dim=1)
class_features = (averaged / averaged.norm(dim=-1, keepdim=True)).float()

print([classes[i] for i in (image_features @ class_features.T).argmax(dim=-1)])
print([classes[i] for i in (video_features @ class_features.T).argmax(dim=-1)])
```

Multiply scores by `model.logit_scale.float().exp()` (about 98.9) to get logits, for example before a
softmax. This does not change the top class.

### Fixed square input size

If you need a single dense batch tensor, use the `squash` or `center_crop` transform instead of the default
`keep_ratio`:

```python
square_processor = AutoImageProcessor.from_pretrained(
    model_id, trust_remote_code=True, transform="squash", size=336
)
batch = square_processor(images, return_tensors="pt")["pixel_values"]  # (2, 3, 336, 336)
with torch.inference_mode():
    square_features = model.get_image_features(batch.to(device=device, dtype=dtype))
```

Changing the transform or resolution changes the embeddings slightly. Use the same settings for everything you
want to compare.

### Compile for throughput (GPU)

Compile the vision tower and the temporal encoder once, right after loading the model:

```python
model.vision_model.encode_patches = torch.compile(model.vision_model.encode_patches)
model.temporal_encoder = torch.compile(model.temporal_encoder)
```

On one NVIDIA H200 in bfloat16 at 448 px (`squash`), this raised throughput from 22.2 to 28.6 videos/s
(16 frames, batch of 4) and from 386 to 493 images/s (batch of 64). The embeddings do not change beyond
bfloat16 rounding. The first call for each new input shape compiles the model, which takes about 15 to 30
seconds. To avoid recompiling, keep the shapes fixed: use `squash` or `center_crop` at one size and the same
number of frames for every video. Lists of variable-size images, which the default `keep_ratio` transform
produces, take a different code path that this does not compile.

## Demos

The [GitHub repository](https://github.com/mistralai/contrastral) includes:

- **Gradio app** (`app.py`): run `uv run python app.py` and open http://localhost:7860. One tab searches the
  example images and videos with text; the other classifies example photos by city, zero-shot.
- **Notebook** (`example.ipynb`): text-to-image/video and image-to-image retrieval and zero-shot
  classification, to run locally or on Colab.

## Model details

- **Parameters:** 1.24B in total: vision transformer 409M, spatio-temporal encoder 50M, text tower 783M.
- **Embedding:** 1,024 dimensions, shared by text, images, and videos.
- **Vision tower:** 24-layer ViT, hidden size 1,024, patch size 14, 2D RoPE,
  and 2×2 patch merging. Images are pooled with a global max (`amax`).
- **Video path:** each frame goes through the vision tower. A 4-layer temporal
  encoder with 3D RoPE then attends across all frames' tokens jointly, and a
  global max pool produces one embedding per clip.
- **Text tower:** 14 layers, hidden size 1,792, causal attention with RoPE. The
  text embedding is taken at the end-of-sequence token.

The exact settings are in `config.json`.

## Preprocessing details

- **Default transform: `keep_ratio` at 448 px.** The longer side is resized to
  448 and the aspect ratio is preserved. Each side is rounded to a multiple of
  28 (patch size 14 × patch merge 2). Resizing uses OpenCV `INTER_AREA`.
- **Other transforms:** `squash` resizes to a square and ignores the aspect
  ratio. `center_crop` takes a square center crop. Both return
  `size × size` tensors, and `size` must be a multiple of 28.
- **Normalization:** CLIP mean `(0.48145466, 0.4578275, 0.40821073)` and
  standard deviation `(0.26862954, 0.26130258, 0.27577711)`.
- **Without OpenCV:** pass `use_cv2_resize=False` to resize with torchvision
  instead. The resulting pixels differ slightly from the default OpenCV resize.
- **Text:** the tokenizer adds the begin- and end-of-sequence tokens
  automatically. The end-of-sequence token is required, because the text
  embedding is read from it. Padding is on the right.

## Training

Contrastral is trained with a CLIP-style symmetric contrastive (InfoNCE) loss with a learned temperature. The
vision and text towers are initialized from internal Mistral checkpoints that had not been trained
contrastively.

- **Stage 1, images.** The vision and text towers are trained on image–text pairs drawn from a deduplicated
  pool of about 7.6B pairs, for about 5.2 trillion tokens (370k steps, on 512 H100 GPUs). Images keep their
  native aspect ratio and are trained at a mix of resolutions: the longer side is capped at 224 px with
  probability 0.9 and at 1036 px with probability 0.1, so the model never specializes in one resolution.
- **Stage 2, videos.** A randomly initialized spatio-temporal encoder is added and aligned, first on 48M video
  clips from public sources and then on a curated mixture of 8.8M clips of at most one minute. The whole model
  is then fine-tuned on the curated mixture, with 10% of batches replayed from the Stage 1 image–text mixture.
  Each clip is represented by 16 uniformly spaced frames. Video training also improves image retrieval and
  keeps image classification on par.

## Limitations

- **Short videos.** Video training uses clips of up to about one minute, represented by 16 frames. Longer
  videos will likely need more frames or segment-level aggregation.
- **One input at a time.** Each input is embedded on its own (an image, a video, or a text); mixed inputs such
  as image plus text are not supported.
- **Scope.** The model targets natural images and videos. Documents, OCR-heavy content and code are out of
  scope for this release.
- **Fine details.** Like every model we evaluated, Contrastral struggles to recognize small details in large,
  native high-resolution images (V\*-classification, introduced in the paper).

## Files on Hugging Face

| File | Purpose |
| --- | --- |
| `model.safetensors`, `config.json` | Weights and model configuration |
| `modeling_mistral_contrastive.py`, `configuration_mistral_contrastive.py` | Model code, loaded by `AutoModel` |
| `image_processing_mistral_contrastive.py`, `image_transforms.py` | Image processor, loaded by `AutoImageProcessor` |
| `preprocessor_config.json` | Default transform and resolution |
| `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json` | Tokenizer |

## Validation

The weights in `model.safetensors` are a tensor-for-tensor copy of the
original checkpoint. The inference code in this package was checked on GPU
against the original training implementation: the minimum cosine similarities
between the two implementations' embeddings were 0.99996 for text, 0.99998 for
images, and 0.99995 for videos.

## Citation

```bibtex
@misc{contrastral2026,
  title  = {Contrastral: Image, Video, and Multilingual Text Embedder},
  author = {Mistral AI},
  year   = {2026},
  note   = {TODO: arXiv identifier}
}
```

## License

TODO: pick before release.

## Repository policy

- **Goal** - this repository accompanies the Contrastral model release: inference examples, demos (gradio app, notebook), and assets. It is the public surface for trying the model, not a framework.
- **Contributions** - issues are welcome. Small PRs (docs, examples, bug fixes) are accepted and reviewed by the maintainers; model weights and training code are not part of this repository.
- **Maintenance level** - best-effort by the Contrastral team. Security issues and CVE-relevant bugs are prioritized; there is no SLA on feature work or model changes.
- **Abandonment** - if the repo becomes unmaintained, it will be archived per Mistral's open-source policy (unfixed CVEs older than a month trigger archival).

> Status: this release is pending validation through Mistral's [Open-Source Release Process (RFC-611)](https://app.notion.com/p/mistralai/Open-Source-Release-Process-at-Mistral-3c76ba59a7fe8145b929c651f1b5ad53). Do not announce publicly before the RFC is validated and the license is set.

