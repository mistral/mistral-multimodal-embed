"""Adapt the paper's five-company headline figure for the blog.

Keeps the logos, model labels, colours and bar order of
`figures/scripts/headline.py` in the paper repository. Scores are the checked-in
snapshot, so this export can be regenerated without the paper checkout:
    uvx --with matplotlib python blog/make_headline_chart.py
"""

from functools import lru_cache
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, HPacker, OffsetImage, TextArea
from matplotlib.colors import to_rgba
from matplotlib.patches import Ellipse, Rectangle
import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
INK = "#1d1d1b"
MUTED = "#52514e"
LOGOS = {
    "Mistral AI": "mistral.png",
    "Meta": "meta.png",
    "Google": "google.png",
    "NVIDIA": "nvidia.png",
    "Alibaba": "qwen.png",
}
BAR_NAME = {
    "ours": "Contrastral",
    "metaclip2_g": "MetaCLIP\n2-bigG",
    "eg2": "Embedding-\nGemma 2",
    "radio_h": "C-RADIO-\nv4-H",
    "qwen": "Qwen3-VL-\nEmb-2B",
    "pe_g": "PE-Core-G",
    "siglip2_g": "SigLIP2-g",
    "videoprism": "VideoPrism-\nLvT-L",
}
TEXT_COLOR = {"eg2": "#B5469A", "radio_h": "#4f7c00"}


@lru_cache(maxsize=None)
def logo(company: str) -> np.ndarray:
    path = HERE / "img" / "logos" / LOGOS[company]
    img = Image.open(path).convert("RGBA")
    scale = 512 / max(img.size)
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.Resampling.LANCZOS)
    return np.asarray(img)


def add_logo(ax: plt.Axes, company: str, x: float) -> None:
    image = OffsetImage(logo(company), zoom=0.030)
    ax.add_artist(AnnotationBbox(image, (x, 0), xycoords=("data", "axes fraction"),
                                 xybox=(0, -11), boxcoords="offset points", frameon=False,
                                 pad=0, annotation_clip=False, zorder=5))


def paired_label(ax: plt.Axes, x: float, y: float, neutral: float, tuned: float, best: str) -> None:
    """Preserve the paper chart's neutral/tuned label, bolding only the best value."""
    def part(value: float, suffix: str = "") -> TextArea:
        shown = f"{value:.1f}"
        return TextArea(shown + suffix, textprops={
            "fontsize": 8.0, "color": INK,
            "fontweight": "bold" if shown == best else "normal",
        })

    packed = HPacker(children=[part(neutral, "/"), part(tuned)], pad=0, sep=0, align="baseline")
    ax.add_artist(AnnotationBbox(packed, (x, y), frameon=False, box_alignment=(0.5, 0),
                                 pad=0, annotation_clip=False, zorder=6))


def validate(panels: list[dict]) -> None:
    titles = ("Image retrieval", "Image classification", "Video retrieval", "Video classification")
    companies = ("Mistral AI", "Meta", "Google", "NVIDIA", "Alibaba")
    if tuple(panel["title"] for panel in panels) != titles:
        raise ValueError("Expected four image/video task panels")
    for panel in panels:
        if tuple(row["company"] for row in panel["models"]) != companies:
            raise ValueError(f"Wrong companies or order in {panel['title']}")
        for row in panel["models"]:
            score, neutral = row["score"], row.get("neutral")
            if not panel["upper_min"] <= score <= panel["upper_max"]:
                raise ValueError(f"Score outside panel bounds: {panel['title']} {row['key']}")
            if neutral is not None and not panel["upper_min"] <= neutral <= score:
                raise ValueError(f"Neutral score outside panel bounds: {panel['title']} {row['key']}")
            if row["key"] not in BAR_NAME or not row["size"]:
                raise ValueError(f"Missing label or size: {panel['title']} {row['key']}")


def draw_panel(fig: plt.Figure, panel: dict, left: float, upper_bottom: float) -> None:
    lo, hi = panel["upper_min"], panel["upper_max"]
    # Four fifths of the plotting height displays the score range; one fifth starts at zero.
    upper = fig.add_axes((left, upper_bottom, 0.43, 0.20))
    lower = fig.add_axes((left, upper_bottom - 0.065, 0.43, 0.05), sharex=upper)
    upper.set_ylim(lo, hi)
    lower.set_ylim(0, 20)
    upper.set_xlim(-0.55, 4.55)
    upper.set_title(f"{panel['title'].title()}, {panel['metric']} (%)", pad=10, fontsize=10.4)

    rows = panel["models"]
    best = f"{max(row['score'] for row in rows):.1f}"
    width, pad = 0.66, 0.016 * (hi - lo)
    # Inset the dashed stroke, including its antialiased edge, so the shaded
    # cap never extends past the full-width solid bar.
    border_width = 1.0  # points
    border_inset = (border_width / 72) * (
        (upper.get_xlim()[1] - upper.get_xlim()[0]) /
        (upper.get_position().width * fig.get_figwidth())
    )
    for x, row in enumerate(rows):
        color = row["color"]
        score, neutral = row["score"], row.get("neutral")
        solid_top = neutral if neutral is not None else score
        lower.bar(x, 20, width=width, color=color, edgecolor="none", zorder=2)
        upper.bar(x, solid_top - lo, bottom=lo, width=width,
                  color=color, edgecolor="none", zorder=2)
        if neutral is not None:
            # Reverse the paper chart's fill order: solid neutral, dashed tuned increment.
            # Fill the tuned cap edge to edge; inset only its dashed outline.
            cap = (x - width / 2, neutral)
            upper.add_patch(Rectangle(cap, width, score - neutral,
                                      facecolor=to_rgba(color, 0.42), edgecolor=color,
                                      hatch="///", linewidth=0, zorder=3))
            upper.add_patch(Rectangle((cap[0] + border_inset, neutral),
                                      width - 2 * border_inset, score - neutral,
                                      fill=False, edgecolor=color, linestyle="--",
                                      linewidth=border_width, zorder=4))
            paired_label(upper, x, score + pad, neutral, score, best)
        else:
            upper.text(x, score + pad, f"{score:.1f}", ha="center", va="bottom", fontsize=8.5,
                       weight="bold" if f"{score:.1f}" == best else "normal", color=INK)

        # Five rounded dents cross each bar at the break. Reuse the same x
        # positions and match their displayed depth on the two differently
        # scaled axes, so the upper and lower edges line up.
        upper_dent_height = 3.0
        lower_dent_height = upper_dent_height * (0.20 / (hi - lo)) / (0.05 / 20)
        dent_width = width / 6
        for dent_x in np.linspace(x - width * 0.39, x + width * 0.39, 5):
            upper.add_patch(Ellipse((dent_x, lo), width=dent_width, height=upper_dent_height,
                                    facecolor="white", edgecolor="none", zorder=5))
            lower.add_patch(Ellipse((dent_x, 20), width=dent_width, height=lower_dent_height,
                                    facecolor="white", edgecolor="none", zorder=5))

        add_logo(lower, row["company"], x)
        name = BAR_NAME[row["key"]]
        lower.annotate(name, (x, 0), xycoords=("data", "axes fraction"), xytext=(0, -21),
                       textcoords="offset points", ha="center", va="top", fontsize=7.0,
                       color=TEXT_COLOR.get(row["key"], color), fontweight="bold",
                       linespacing=0.9, annotation_clip=False)
        n_lines = name.count("\n") + 1
        lower.annotate(f"({row['size']})", (x, 0), xycoords=("data", "axes fraction"),
                       xytext=(0, -21 - n_lines * 7.0 * 0.9 - 1), textcoords="offset points",
                       ha="center", va="top", fontsize=6.6, color=INK, annotation_clip=False)

    for ax in (upper, lower):
        ax.set_xticks([])
        ax.grid(False)
        ax.tick_params(axis="y", labelsize=7.4, colors=MUTED, length=2.5, pad=3)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(MUTED)
        ax.spines["left"].set_linewidth(0.6)
    upper.set_yticks(range(lo, hi + 1, 10))
    lower.set_yticks((0, 10, 20))

    # Small axis slashes mark the omitted score interval without cutting the bars.
    d = 0.012
    for ax, ys in ((upper, (-d, d)), (lower, (1 - d, 1 + d))):
        ax.plot((-d, d), ys, transform=ax.transAxes, color=MUTED,
                linewidth=0.7, clip_on=False)


def main() -> None:
    panels = json.loads((HERE / "headline_data.json").read_text())["panels"]
    validate(panels)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "font.size": 8.5,
        "text.color": INK,
    })
    fig = plt.figure(figsize=(9.2, 5.1), dpi=180, facecolor="white")
    for panel, (left, y) in zip(panels, ((0.05, 0.71), (0.55, 0.71),
                                        (0.05, 0.245), (0.55, 0.245)), strict=True):
        draw_panel(fig, panel, left, y)
    output = HERE / "img" / "headline.png"
    fig.savefig(output, dpi=180, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
