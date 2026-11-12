# TODO — before making the repo public

## Naming

- [ ] Reviewer pass on the new assets for identifiable content (Claude-vision flags: image_0 billboard faces, image_9 partial head bottom-right, image_10 two foreground tourists, image_22 beach crowd + partial limb, video_0 distant spectators) — crop or drop any that are uncomfortable before publishing

- [ ] **Confirm "Contrastral" as the official name** (repo, HF model id, paper, blog post) — all references use "Contrastral" today; align the HF repo id and paper title if the final name differs

## Content

- [x] Replace demo assets with personal phone-gallery photos/videos (26 images + 1 video, metadata stripped, <=1024px, renamed image_N/video_N)
- [ ] Re-run `example.ipynb` with the repo uv env (the current outputs were produced in a different environment)
- [ ] Replace the hardcoded local `MODEL_PATH` in `example.ipynb` and `app.py` with `mistralai/Contrastral` before publishing
- [ ] Pick the license (proposed: Apache-2.0) and set it in `pyproject.toml` + README (currently `TODO`)
- [ ] Fill in the README placeholder links: blog post, arXiv
- [ ] Confirm the Hugging Face model repo (`mistralai/Contrastral`) is public/gated and the README link + quickstart `model_id` work end-to-end

## Release process (RFC-611)

- [ ] RFC validated: https://app.notion.com/p/4146ba59a7fe81d28f9aceb0697be300 — needs the three sponsors (Product / OSS committee / maintainer) and Director-level sign-off
- [ ] Announce in `#product-open-source` after validation

## Pre-publication cleanup

- [ ] Remove all temporary/internal notes (this TODO, the RFC status note in the README, any leftover scaffolding)
- [ ] Squash all commits into one clean initial commit to remove the history
- [ ] Final review of the repo surface (README, code, assets, links)
