#!/usr/bin/env bash
# Rebuild the private blog preview from contrastral.md: index.html + PDF.
set -euo pipefail
cd "$(dirname "$0")"
uvx --with markdown python build.py
uvx --with "playwright==1.64.1" python - <<'PY'
import pathlib
from playwright.sync_api import sync_playwright
css = """@page{size:A4;margin:14mm 0}
figure,table,tr,li{break-inside:avoid;page-break-inside:avoid}
h2,h3{break-after:avoid;page-break-after:avoid}
h3+p{break-inside:avoid;page-break-inside:avoid}
main{padding-top:0}"""
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page()
    pg.goto("file://" + str(pathlib.Path("index.html").resolve())); pg.add_style_tag(content=css)
    pg.wait_for_timeout(500)
    pg.pdf(path="contrastral_preview.pdf", format="A4", print_background=True, prefer_css_page_size=True)
    b.close()
PY
echo "PDF: blog/contrastral_preview.pdf"
