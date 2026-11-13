"""Draw the five-company blog comparison from the checked-in result snapshot.

From the repository root:
    uvx --with matplotlib python blog/make_headline_chart.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
INK = "#1D1D1B"
MUTED = "#696863"
DISPLAY = {
    "ours": "Contrastral",
    "metaclip2_g": "MetaCLIP\n2-bigG",
    "eg2": "Embedding\nGemma 2",
    "radio_h": "C-RADIO\nv4-H",
    "qwen": "Qwen3-VL\nEmbedding-2B",
    "pe_g": "PE-Core-G",
    "siglip2_g": "SigLIP2-g",
    "videoprism": "VideoPrism\nLvT-L",
}


def validate(panels: list[dict]) -> None:
    expected = ("Image retrieval", "Image classification", "Video retrieval", "Video classification")
    if tuple(panel["title"] for panel in panels) != expected:
        raise ValueError("Expected image/video retrieval and classification panels")
    companies = ("Mistral AI", "Meta", "Google", "NVIDIA", "Alibaba")
    for panel in panels:
        if tuple(row["company"] for row in panel["models"]) != companies:
            raise ValueError(f"Wrong companies or order in {panel['title']}")
        for row in panel["models"]:
            score = row["score"]
            neutral = row.get("neutral")
            if not (panel["upper_min"] <= score <= panel["upper_max"]):
                raise ValueError(f"Score outside panel bounds: {panel['title']} {row['key']}")
            if neutral is not None and not (panel["upper_min"] <= neutral <= score):
                raise ValueError(f"Neutral score outside panel bounds: {panel['title']} {row['key']}")
            if not row["label"] or not row["size"] or row["key"] not in DISPLAY:
                raise ValueError(f"Missing model metadata in {panel['title']}")


def draw_panel(fig: plt.Figure, panel: dict, x0: float, y_top: float, width: float) -> None:
    """The 0–20 segment takes one quarter of the plotting height; the rest resumes after a break."""
    upper_min, upper_max = panel["upper_min"], panel["upper_max"]
    top = fig.add_axes((x0, y_top, width, 0.24))
    bottom = fig.add_axes((x0, y_top - 0.10, width, 0.08), sharex=top)
    top.set_ylim(upper_min, upper_max)
    bottom.set_ylim(0, 20)
    top.set_xlim(-0.55, 4.55)
    top.set_title(f"{panel['title'].capitalize()} · {panel['metric']} (%)",
                  fontsize=13, weight="bold", color=INK, pad=10)

    bar_width = 0.59
    for x, row in enumerate(panel["models"]):
        color = row["color"]
        score = row["score"]
        neutral = row.get("neutral")
        solid_top = neutral if neutral is not None else score
        # Both separated portions of every bar originate from the same zero baseline.
        bottom.bar(x, 20, width=bar_width, color=color, edgecolor="none", zorder=2)
        top.bar(x, solid_top - upper_min, bottom=upper_min, width=bar_width,
                color=color, edgecolor="none", zorder=2)
        if neutral is not None:
            # Untuned/neutral is solid; only the task-tuned extension is dashed.
            top.bar(x, score - neutral, bottom=neutral, width=bar_width,
                    facecolor="white", edgecolor=color, linestyle="--", linewidth=1.65, zorder=3)
            value = f"{neutral:.1f} / {score:.1f}"
        else:
            value = f"{score:.1f}"
        top.text(x, score + 0.9, value, ha="center", va="bottom", fontsize=9.2,
                 weight="bold" if row["key"] == "ours" else "normal", color=INK)
        bottom.text(x, -0.19, row["company"], transform=bottom.get_xaxis_transform(),
                    ha="center", va="top", fontsize=8.4, weight="bold", color=INK)
        name = DISPLAY[row["key"]]
        bottom.text(x, -0.48, name, transform=bottom.get_xaxis_transform(),
                    ha="center", va="top", fontsize=8.4, linespacing=0.94, color=INK,
                    weight="bold" if row["key"] == "ours" else "normal")
        bottom.text(x, -0.48 - 0.17 * (name.count("\n") + 1), f"({row['size']})",
                    transform=bottom.get_xaxis_transform(), ha="center", va="top",
                    fontsize=7.8, color=MUTED)

    for ax in (top, bottom):
        ax.set_xticks([])
        ax.grid(False)
        ax.tick_params(axis="y", labelsize=8.5, colors=MUTED, length=3, pad=3)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(MUTED)
        ax.spines["left"].set_linewidth(0.8)
    top.set_yticks(range(upper_min, upper_max + 1, 10))
    bottom.set_yticks((0, 10, 20))

    # Marks on both sides identify the omitted score interval.
    d = 0.012
    for x in (0, 1):
        kw = {"color": MUTED, "linewidth": 1.0, "clip_on": False}
        top.plot((x - d, x + d), (-d, d), transform=top.transAxes, **kw)
        bottom.plot((x - d, x + d), (1 - d, 1 + d), transform=bottom.transAxes, **kw)


def main() -> None:
    panels = json.loads((HERE / "headline_data.json").read_text())["panels"]
    validate(panels)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig = plt.figure(figsize=(10.8, 10.2), dpi=180, facecolor="white")
    for panel, (x0, y) in zip(panels, ((0.045, 0.69), (0.535, 0.69),
                                      (0.045, 0.22), (0.535, 0.22)), strict=True):
        draw_panel(fig, panel, x0, y, 0.43)
    out = HERE / "img" / "headline.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
