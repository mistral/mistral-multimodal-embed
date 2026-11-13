"""Adapt the paper's five-company headline figure for the blog.

Keeps the logos, model labels, colours and bar order of
`figures/scripts/headline.py` in the paper repository. Scores are the checked-in
snapshot, so this export can be regenerated without the paper checkout:
    uvx --with matplotlib python blog/make_headline_chart.py
"""

import json
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, HPacker, OffsetImage, TextArea
from matplotlib.patches import Polygon, Rectangle
from matplotlib.transforms import Bbox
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
    image = OffsetImage(logo(company), zoom=0.040)
    ax.add_artist(
        AnnotationBbox(
            image,
            (x, 0),
            xycoords=("data", "axes fraction"),
            xybox=(0, -13),
            boxcoords="offset points",
            frameon=False,
            pad=0,
            annotation_clip=False,
            zorder=5,
        )
    )


def paired_label(ax: plt.Axes, x: float, y: float, neutral: float, tuned: float, best: str) -> None:
    """Preserve the paper chart's neutral/tuned label, bolding only the best value."""

    def part(value: float, suffix: str = "") -> TextArea:
        shown = f"{value:.1f}"
        is_best = shown == best
        return TextArea(
            shown + suffix,
            textprops={
                "fontsize": 11.0,
                "color": INK,
                "fontweight": "bold" if is_best else "normal",
                "path_effects": [path_effects.withStroke(linewidth=0.4, foreground=INK)] if is_best else [],
            },
        )

    packed = HPacker(children=[part(neutral, "/"), part(tuned)], pad=0, sep=0, align="baseline")
    ax.add_artist(
        AnnotationBbox(packed, (x, y), frameon=False, box_alignment=(0.5, 0), pad=0, annotation_clip=False, zorder=6)
    )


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
    # Three quarters of the plotting height displays the score range;
    # the lower quarter starts at zero.
    upper_height, lower_height = 0.1875, 0.0625
    upper = fig.add_axes((left, upper_bottom, 0.43, upper_height))
    lower = fig.add_axes((left, upper_bottom - lower_height - 0.020, 0.43, lower_height), sharex=upper)
    upper.set_ylim(lo, hi)
    lower.set_ylim(0, 20)
    upper.set_xlim(-0.55, 4.55)
    upper.set_title(f"{panel['title'].title()}, {panel['metric']} (%)", pad=13, fontsize=14.0)

    rows = panel["models"]
    best = f"{max(row['score'] for row in rows):.1f}"
    width, pad = 0.66, 0.016 * (hi - lo)
    for x, row in enumerate(rows):
        color = row["color"]
        score, neutral = row["score"], row.get("neutral")
        solid_top = neutral if neutral is not None else score
        lower.bar(x, 20, width=width, color=color, edgecolor="none", zorder=2)
        upper.bar(x, solid_top - lo, bottom=lo, width=width, color=color, edgecolor="none", zorder=2)
        if neutral is not None:
            # Reverse the paper chart's fill order: solid neutral, dashed tuned increment.
            # Clip the dashed stroke to the solid bar's raster bounds so its
            # visible side edges follow the full-width fill exactly.
            cap = (x - width / 2, neutral)
            cap_fill = Rectangle(
                cap, width, score - neutral, facecolor="white", edgecolor=color, hatch="///", linewidth=0, zorder=3
            )
            upper.add_patch(cap_fill)
            cap_border = Rectangle(
                cap, width, score - neutral, fill=False, edgecolor=color, linestyle="--", linewidth=1.2, zorder=4
            )
            upper.add_patch(cap_border)
            left_px, right_px = upper.transData.transform(((cap[0], neutral), (cap[0] + width, neutral)))[:, 0]
            cap_border.set_clip_box(
                Bbox.from_extents(
                    np.ceil(left_px - 0.5),
                    upper.bbox.y0,
                    np.ceil(right_px - 0.5),
                    upper.bbox.y1,
                )
            )
            paired_label(upper, x, score + pad, neutral, score, best)
        else:
            is_best = f"{score:.1f}" == best
            upper.text(
                x,
                score + pad,
                f"{score:.1f}",
                ha="center",
                va="bottom",
                fontsize=11.5,
                weight="bold" if is_best else "normal",
                color=INK,
                path_effects=[path_effects.withStroke(linewidth=0.4, foreground=INK)] if is_best else [],
            )

        # Eight fine triangular cutouts mark the break without dominating the bars.
        # Shared x coordinates align every tip on the two sides of the break.
        centers = np.linspace(x - width * 0.42, x + width * 0.42, 8)
        half_base = width * 0.04
        dent_fraction = 0.035
        for ax, edge_y, depth, direction in (
            (upper, lo, dent_fraction * (hi - lo), 1),
            (lower, 20, dent_fraction * 20 * upper_height / lower_height, -1),
        ):
            outside = edge_y - direction * depth
            for center in centers:
                points = [
                    (center - half_base, edge_y),
                    (center, edge_y + direction * depth),
                    (center + half_base, edge_y),
                    (center + half_base, outside),
                    (center - half_base, outside),
                ]
                ax.add_patch(Polygon(points, closed=True, facecolor="white", edgecolor="none", zorder=5))

        add_logo(lower, row["company"], x)
        name = BAR_NAME[row["key"]]
        lower.annotate(
            name,
            (x, 0),
            xycoords=("data", "axes fraction"),
            xytext=(0, -25),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=8.0,
            color=TEXT_COLOR.get(row["key"], color),
            fontweight="bold",
            linespacing=0.9,
            annotation_clip=False,
        )
        n_lines = name.count("\n") + 1
        lower.annotate(
            f"({row['size']})",
            (x, 0),
            xycoords=("data", "axes fraction"),
            xytext=(0, -25 - n_lines * 8.0 * 0.9 - 1),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=7.3,
            color=INK,
            annotation_clip=False,
        )

    for ax in (upper, lower):
        ax.set_xticks([])
        ax.grid(False)
        ax.tick_params(axis="y", labelsize=9.4, colors=MUTED, length=2.5, pad=3)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(MUTED)
        ax.spines["left"].set_linewidth(0.6)
    upper.set_yticks(range(lo, hi + 1, 10))
    lower.set_yticks((0, 10, 20))

    # Small axis slashes mark the omitted score interval without cutting the bars.
    d = 0.012
    for ax, ys in ((upper, (-d, d)), (lower, (1 - d, 1 + d))):
        ax.plot((-d, d), ys, transform=ax.transAxes, color=MUTED, linewidth=0.7, clip_on=False)


def main() -> None:
    panels = json.loads((HERE / "headline_data.json").read_text())["panels"]
    validate(panels)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
            "font.size": 8.5,
            "text.color": INK,
        }
    )
    fig = plt.figure(figsize=(9.2, 5.1), dpi=180, facecolor="white")
    # Keep the panel tops and the lower baselines fixed as the break moves up.
    for panel, (left, y) in zip(panels, ((0.05, 0.7225), (0.55, 0.7225), (0.05, 0.2325), (0.55, 0.2325)), strict=True):
        draw_panel(fig, panel, left, y)
    output = HERE / "img" / "headline.png"
    fig.savefig(output, dpi=180, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
