# TODO — before making the repo public

## Naming

- [ ] **Confirm "Contrastral" as the official name** (repo, HF model id, paper, blog post) — all references use "Contrastral" today; align the HF repo id and paper title if the final name differs

## Content

- [ ] Replace `assets/images/*` and `assets/videos/*` with photos/videos from our personal phone galleries (avoid licensing issues with the current mixtape-derived clips); update `assets/manifest.json` accordingly (queries/scores were computed against the old assets)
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
