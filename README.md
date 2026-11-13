# Contrastral

**One embedding space for text, images and videos** - a contrastive dual encoder
that maps all three modalities into a shared, L2-normalized 1024-dimensional space.
Use it for text<->video/image retrieval, zero-shot image/image classification, and similarity search.

<p align="center">
  <img src="assets/pull_figure.png" alt="Contrastral pull figure" width="800">
</p>

## Links

- 📝 **Blog post**: [TODO - coming soon]()
- 🤗 **Code & weights on Hugging Face**: [mistralai/Contrastral](https://huggingface.co/mistralai/Contrastral)
- 📄 **Paper (arXiv)**: [TODO - arXiv link coming soon]()

## Setup

This repo uses [uv](https://docs.astral.sh/uv/). Python **3.13+**.

```bash
uv sync --extra cpu     # CPU-only torch
uv sync --extra cu130   # CUDA 13.0 torch
uv sync --extra cpu --extra dev   # + dev tooling
```

The torch accelerator is selected via the `cpu` / `cu130` extras (see `[tool.uv.sources]` in `pyproject.toml`).
For other accelerators and platform combinations, follow the
[official uv PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/).

## Quickstart

The checkpoint is a self-contained HuggingFace package:
model code ships alongside the weights and loads with `trust_remote_code=True`.

```python
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

model_id = "mistralai/Contrastral"  # or a local path to the HF package
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32

model = AutoModel.from_pretrained(model_id, trust_remote_code=True, dtype=dtype).eval().to(device)
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
processor = AutoImageProcessor.from_pretrained(model_id, trust_remote_code=True)

# --- text ---
tok = tokenizer(
    ["iconic windmill", "a gothic cathedral"],
    padding=True,
    return_tensors="pt",
)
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

# features are 1024-dimensional and L2-normalized
cos = image_features @ text_features.T
print(cos)  # (num_images, num_texts)
```

All returned features are L2-normalized, so a dot product is their cosine similarity.

## Demos

**Gradio app** (`app.py`): run `uv run python app.py` and open http://localhost:7860.
Two tabs:
- text -> image/video retrieval,
- zero-shot city classification.

**Notebook** (`example.ipynb`): a full example to run on your own infra or with Colab,
covering both retrieval and classification.

## Citation

```bibtex
@article{contrastral,
  title   = {Contrastral: One Embedding Space for Text, Images and Videos},
  author  = {Lastname, Firstname and Lastname, Firstname},  % TODO: fill author list
  year    = {2026},
  journal = {arXiv preprint arXiv:TODO},  % TODO: fill with the arXiv link
}
```

## License

TODO - pick before release.

## Repository policy

- **Goal** - this repository accompanies the Contrastral model release: inference examples, demos (gradio app, notebook), and assets. It is the public surface for trying the model, not a framework.
- **Contributions** - issues are welcome. Small PRs (docs, examples, bug fixes) are accepted and reviewed by the maintainers; model weights and training code are not part of this repository.
- **Maintenance level** - best-effort by the Contrastral team. Security issues and CVE-relevant bugs are prioritized; there is no SLA on feature work or model changes.
- **Abandonment** - if the repo becomes unmaintained, it will be archived per Mistral's open-source policy (unfixed CVEs older than a month trigger archival).

> Status: this release is pending validation through Mistral's [Open-Source Release Process (RFC-611)](https://app.notion.com/p/mistralai/Open-Source-Release-Process-at-Mistral-3c76ba59a7fe8145b929c651f1b5ad53). Do not announce publicly before the RFC is validated and the license is set.

