"""Render contrastral.md to a self-contained local preview (index.html, images inlined). Private draft."""

import base64
import pathlib
import re

import markdown

HERE = pathlib.Path(__file__).parent
src = (HERE / "contrastral.md").read_text()
src = re.sub(r"<!--.*?-->", "", src, flags=re.S)
title = re.match(r"# (.+)", src).group(1)
src = re.sub(r"^# .+\n", "", src)
src = re.sub(r"==(.+?)==", r"<mark>\1</mark>", src, flags=re.S)


def fig(m):  # image + caption, image inlined as base64 so the HTML is one file
    cap, path = m.group(1), m.group(2)
    b64 = base64.b64encode((HERE / path).read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{b64}"><figcaption>{cap}</figcaption></figure>'


src = re.sub(r"^!\[(.*?)\]\((.*?)\)$", fig, src, flags=re.M)
body = markdown.markdown(src, extensions=["tables", "fenced_code"])
css = """
body{font-family:Inter,Helvetica,Arial,sans-serif;color:#1a1a1a;margin:0;background:#fff}
.hdr{background:linear-gradient(90deg,#ffd800,#ffaf00,#ff8205,#fa500f,#e10500);height:8px}
main{max-width:760px;margin:0 auto;padding:40px 24px 80px;line-height:1.62;font-size:17px}
.kicker{color:#fa500f;font-weight:600;font-size:14px;letter-spacing:.04em;text-transform:uppercase}
h1{font-size:44px;line-height:1.1;margin:8px 0 6px}
.meta{color:#777;font-size:14px;margin-bottom:28px}
.draft{background:#fff4e5;border:1px solid #fa500f;border-radius:6px;padding:10px 14px;font-size:14px;margin-bottom:28px}
h2{font-size:28px;margin:48px 0 10px}
h3{font-size:20px;margin:32px 0 6px}
figure{margin:28px 0;}
figure img{width:100%;border:1px solid #eee;border-radius:6px}
figcaption{font-style:italic;color:#555;font-size:14px;margin-top:6px}
blockquote{margin:24px 0;padding:14px 18px;background:#f6f6f4;border:1px solid #e3e3e0;border-left:4px solid #fa500f;border-radius:6px;font-size:15px;line-height:1.55;break-inside:avoid;page-break-inside:avoid}
blockquote p{margin:0}
mark{background:#ffe58a;padding:0 2px}
table{border-collapse:collapse;width:100%;margin:32px 0;font-size:15px}
td,th{border-bottom:1px solid #e5e5e5;padding:8px 10px;text-align:left;vertical-align:top}
th{background:#fa500f;color:#fff}
td:first-child{font-weight:600;width:28%}
code{background:#f4f4f4;padding:1px 4px;border-radius:3px;font-size:14px}
"""
html = f"""<!doctype html><html><head><meta charset="utf-8"><title>{title} (private draft)</title>
<style>{css}</style></head><body><div class="hdr"></div><main>
<div class="kicker">Research</div><h1>{title}</h1>
<div class="meta"><mark>November 24, 2026</mark> · By Mistral</div>
<div class="draft"><b>Private draft, not for distribution.</b> Yellow highlights: to confirm before release
(licence, Hugging Face and technical-report links, date). Figures are the paper figures and will be redone
by Design.</div>
{body}</main></body></html>"""
(HERE / "index.html").write_text(html)
print("wrote", HERE / "index.html", len(html) // 1024, "KB")
