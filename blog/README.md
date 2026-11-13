# Contrastral blog draft

[contrastral.md](contrastral.md) is a private review draft. The PDF preview is [contrastral_preview.pdf](contrastral_preview.pdf).

## Charts

The five-company headline chart adapts the paper’s `figures/scripts/headline.py` layout, including its logos and model labels. It reads [headline_data.json](headline_data.json), a snapshot of the generated evaluation results, and selects the best-scoring model from each company separately for each task group. Regenerate it with:

```bash
uvx --with matplotlib python blog/make_headline_chart.py
```

The two retrieval bar charts are generated from [chart_data.json](chart_data.json), a snapshot of the paper's generated `tables/longcaption.tex` and `tables/xm3600.tex` results. It contains the plotted R@1 scores, model names and total parameter counts. If the paper results change, update this snapshot, then regenerate the charts from this repository without a paper checkout:

```bash
uvx --with matplotlib python blog/make_result_charts.py
```

The inference chart (`img/accuracy_vs_latency_grid_448.png`) is an exported paper figure. Its generator depends on the paper repository's evaluation code and raw H200 timing logs, so the export is included here for review.

To rebuild the PDF after editing the Markdown or a figure:

```bash
bash blog/make_pdf.sh
```

The PDF builder writes `blog/index.html` as a local intermediate file.
