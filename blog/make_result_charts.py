"""Regenerate the two retrieval charts from the checked-in paper result snapshot.

From the repository root:
    uvx --with matplotlib python blog/make_result_charts.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "img"
ORANGE = "#FA500F"
GRAY = "#ABA9A4"
INK = "#1D1D1B"
MUTED = "#696863"
GRID = "#E8E6E2"


def load_rows(section: str, columns: tuple[str, ...]) -> list[dict]:
    data = json.loads((HERE / "chart_data.json").read_text())
    rows = data[section]
    keys = [row["key"] for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Duplicate model in {section}")
    for row in rows:
        if not row["label"] or not row["size"]:
            raise ValueError(f"Missing model label or size in {section}: {row}")
        for column in columns:
            value = row[column]
            if value is not None and (not isinstance(value, (int, float)) or not 0 <= value <= 100):
                raise ValueError(f"Invalid {column} score for {row['key']}: {value}")
    return rows


def draw_chart(
    output: str,
    title: str,
    note: str,
    groups: tuple[tuple[str, str], ...],
    rows: list[dict],
    height: float,
) -> None:
    """Draw a Timestral-style horizontal ranking with model sizes and direct value labels."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5})
    fig, ax = plt.subplots(figsize=(9.2, height), dpi=180)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.075, top=0.885)
    fig.text(0.06, 0.968, title, fontsize=17, weight="bold", color=INK, va="top")
    fig.text(0.06, 0.925, note, fontsize=10, color=MUTED, va="top")

    cursor = 0.0
    headings = []
    bars = []
    for label, column in groups:
        if label:
            headings.append((cursor, label))
            cursor += 0.84
        else:
            cursor += 0.65
        ranked = sorted(rows, key=lambda row: row[column] if row[column] is not None else -1, reverse=True)
        for row in ranked:
            bars.append((cursor, row, row[column]))
            cursor += 0.72
        cursor += 0.52

    ax.set_xlim(-70, 112)
    ax.set_ylim(cursor - 0.20, -0.55)
    for tick in range(0, 101, 20):
        ax.axvline(tick, color=GRID, lw=0.75, zorder=0)
    ax.axvline(0, color="#BAB8B3", lw=0.85, zorder=1)

    for y, label in headings:
        ax.text(-68, y, label, ha="left", va="center", fontsize=12.5, weight="bold", color=INK)
        ax.hlines(y + 0.36, -68, 108, color=GRID, lw=0.65, zorder=0)
    ax.text(
        -8.5,
        headings[0][0] if headings else -0.16,
        "Size",
        ha="center",
        va="center",
        fontsize=9.6,
        weight="bold",
        color=MUTED,
    )

    for y, row, value in bars:
        ours = row["key"] == "ours"
        ax.text(
            -18, y, row["label"], ha="right", va="center", fontsize=10.2, weight="bold" if ours else "normal", color=INK
        )
        ax.text(-8.5, y, row["size"], ha="center", va="center", fontsize=9.8, color=MUTED)
        if value is None:
            ax.text(1.6, y, "n/a", ha="left", va="center", fontsize=10.2, color=MUTED)
            continue
        ax.barh(y, value, height=0.49, color=ORANGE if ours else GRAY, edgecolor="none", zorder=2)
        ax.text(
            value + 1.6,
            y,
            f"{value:.1f}",
            ha="left",
            va="center",
            fontsize=10.2,
            weight="bold" if ours else "normal",
            color=INK,
        )

    ax.set_yticks([])
    ax.set_xticks(range(0, 101, 20))
    ax.set_xticklabels([str(x) for x in range(0, 101, 20)], color=MUTED)
    ax.tick_params(axis="x", length=0, pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / output
    fig.savefig(path, dpi=180, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    draw_chart(
        "long_context_retrieval.png",
        "Long-context retrieval",
        "Four-benchmark mean R@1 (%) · higher is better ↑",
        (("", "mean"),),
        load_rows("long_context", ("mean",)),
        7.6,
    )
    draw_chart(
        "xm3600_retrieval.png",
        "Multilingual retrieval",
        "R@1 (%) · mean of both retrieval directions · higher is better ↑",
        (
            ("All 36 languages", "All 36 languages"),
            ("Other 35 languages", "Other 35 languages"),
            ("English", "English"),
        ),
        load_rows("xm3600", ("English", "Other 35 languages", "All 36 languages")),
        6.7,
    )


if __name__ == "__main__":
    main()
