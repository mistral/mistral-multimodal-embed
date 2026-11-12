# Contrastral

**One embedding space for text, images and videos** — a contrastive dual encoder that maps all three modalities into a shared, L2-normalized 1024-d space, so a dot product between any two embeddings is their cosine similarity. Use it for text↔video/image retrieval, zero-shot video and image classification, and similarity search.

<p align="center">
  <img src="assets/pull_figure.png" alt="Contrastral pull figure" width="800">
</p>

## Links

- 📝 **Blog post**: [TODO — coming soon]()
- 🤗 **Code & weights on Hugging Face**: [mistralai/Contrastral](https://huggingface.co/mistralai/Contrastral)
- 📄 **Paper (arXiv)**: [TODO — arXiv link coming soon]()

## Setup

This repo uses [uv](https://docs.astral.sh/uv/). Python **3.13**.

```bash
uv sync --extra cpu     # CPU-only torch
uv sync --extra cu130   # CUDA 13.0 torch
uv sync --extra cpu --extra dev   # + dev tooling
```

The torch accelerator is selected via the `cpu` / `cu130` extras (see `[tool.uv.sources]` in `pyproject.toml`); for other accelerators and platform combinations, follow the [official uv PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/). Run everything through `uv run`, e.g.:

```bash
uv run python app.py
```

## Quickstart

The checkpoint is a self-contained HuggingFace package: model code ships alongside the weights and loads with `trust_remote_code=True`.

```python
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

model_id = "mistralai/Contrastral"  # or a local path to the HF package
device, dtype = "cuda", torch.bfloat16  # on CPU: "cpu", torch.float32

model = AutoModel.from_pretrained(model_id, trust_remote_code=True, dtype=dtype).eval().to(device)
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
processor = AutoImageProcessor.from_pretrained(model_id, trust_remote_code=True)

# --- text ---
tok = tokenizer(["a person cooking in a kitchen", "a dog running on a beach"],
                padding=True, return_tensors="pt")
with torch.inference_mode():
    text_features = model.get_text_features(tok.input_ids.to(device), tok.attention_mask.to(device))

# --- images ---
images = [Image.open("assets/images/demo_image_0.jpg").convert("RGB"),
          Image.open("assets/images/demo_image_1.jpg").convert("RGB")]
pixel_values = [p.to(device=device, dtype=dtype) for p in processor(images)["pixel_values"]]
with torch.inference_mode():
    image_features = model.get_image_features(pixel_values)

# both are 1024-d, L2-normalized: a dot product is a cosine similarity
print(image_features @ text_features.T)  # (2, 2): images x texts
```

All returned features are L2-normalized float32, so a dot product is a cosine similarity. For zero-shot classification, render each class with several prompt templates ("a photo of a {}", "a drawing of a {}", …), average the **unnormalized** text embeddings per class, then L2-normalize once — see the demo notebook.

## Demos

- **Gradio app** (`app.py`): two tabs — text → image/video retrieval and zero-shot image classification with CLIP-style prompt ensembling, pre-loaded with the assets in `assets/`. Run it with `uv run python app.py` (open http://localhost:7860). The model source is the `CONTRASTRAL_MODEL` env var: an HF model id (default `mistralai/Contrastral`) or a local path to the self-contained HF package. To host on HF Spaces: create a Gradio-SDK Space with this repo's files, set `CONTRASTRAL_MODEL` (plus `HF_TOKEN` if the model repo is restricted) as Space secrets; a single small GPU (L4) is plenty, CPU works too at fp32. Videos decode with OpenCV, so no ffmpeg/torchcodec version matching is needed.
- **Notebook** (`example.ipynb`): a walkthrough for Colab or your own infra — embed a folder of images, videos and captions, then run text→media and video→caption retrieval plus prompt-ensembled classification, with rich displays via [mediapy](https://github.com/google/mediapy) and [lovely-tensors](https://github.com/xl0/lovely-tensors).

## Assets

`assets/` holds the demo media: 7 images and 3 videos (≤10s) used by the demos, plus `manifest.json` mapping each to its retrieval query and score.

## License

TODO — pick before release.

## Repository policy

- **Goal** — this repository accompanies the Contrastral model release: inference examples, demos (gradio app, notebook), and assets. It is the public surface for trying the model, not a framework.
- **Contributions** — issues are welcome. Small PRs (docs, examples, bug fixes) are accepted and reviewed by the maintainers; model weights and training code are not part of this repository.
- **Maintenance level** — best-effort by the Contrastral team. Security issues and CVE-relevant bugs are prioritized; there is no SLA on feature work or model changes.
- **Abandonment** — if the repo becomes unmaintained, it will be archived per Mistral's open-source policy (unfixed CVEs older than a month trigger archival).

> Status: this release is pending validation through Mistral's [Open-Source Release Process (RFC-611)](https://app.notion.com/p/mistralai/Open-Source-Release-Process-at-Mistral-3c76ba59a7fe8145b929c651f1b5ad53). Do not announce publicly before the RFC is validated and the license is set.

