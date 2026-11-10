# Gradio demo

Two-tab demo of Contrastral:

1. **Text → image / video retrieval** — 3 pre-loaded queries against 7
   pre-loaded images and 3 pre-loaded videos (≤10s), ranked by cosine
   similarity. Type any query you like.
2. **Image classification** — zero-shot classification of an uploaded image
   over 10 categories using CLIP-style prompt ensembling (40 standard
   ImageNet templates per category; unnormalized text embeddings averaged
   per class, then L2-normalized once).

## Run locally

```bash
uv sync --extra cpu      # or --extra cu130 for CUDA (repo root)
uv run python gradio_demo/app.py   # open http://localhost:7860
```

The model source is the `CONTRASTRAL_MODEL` env var: an HF model id
(default `mistralai/Contrastral-1.5`) or a local path to the self-contained
HF package. On HF Spaces, set it as a Space secret (plus `HF_TOKEN` if the
model repo is gated). A single small GPU (L4) is plenty; CPU works too
(fp32, slower). Videos decode with OpenCV, so no ffmpeg/torchcodec version
matching is needed.

## Assets

`assets/` (repo root) holds the 7 images and 3 videos the demo pre-loads;
`assets/manifest.json` maps each asset to the retrieval query it was
selected for, with scores. `smoke_app.py` drives both tabs via
`gradio_client` against a running app.
