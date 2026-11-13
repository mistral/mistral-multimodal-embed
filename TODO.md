# TODO - before making the repo public

## Naming

- [ ] **Confirm "Contrastral" as the official name** (repo, HF model id, paper, blog post) - all references use "Contrastral" today; align the HF repo id and paper title if the final name differs

## Content

- [x] Replace demo assets with personal phone-gallery photos/videos (metadata stripped, <=1024px, renamed image_NN/video_NN)
- [ ] Re-run `example.ipynb` top to bottom with the repo uv env (current outputs are from a different environment and a partial re-run)
- [ ] Replace the hardcoded local `MODEL_PATH` in `example.ipynb` and `app.py` with `mistralai/Contrastral` before publishing (and drop the TODO comments)
- [ ] Pick the license (proposed: Apache-2.0) and set it in `pyproject.toml` + README (currently `TODO`)
- [ ] Fill in the README placeholder links: blog post, arXiv
- [ ] Confirm the Hugging Face model repo (`mistralai/Contrastral`) is public/gated and the README link + quickstart `model_id` work end-to-end
- [ ] Decide the fate of `blog/` (private review draft, 24 tracked files incl. a PDF preview) - exclude from the public release or finalize; its scripts need matplotlib/markdown which are not in pyproject (the blog README documents the `uvx --with` workaround)

## Release process (RFC-611)

- [ ] RFC validated: https://app.notion.com/p/4146ba59a7fe81d28f9aceb0697be300 - needs the three sponsors (Product / OSS committee / maintainer) and Director-level sign-off
- [ ] Announce in `#product-open-source` after validation

## Pre-publication cleanup

- [ ] Remove all temporary/internal notes (this TODO, the RFC status note in the README, any leftover scaffolding)
- [ ] Squash all commits into one clean initial commit to remove the history
- [ ] Final review of the repo surface (README, code, assets, links)
