"""Render observed cells and show the selected and reference paths."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

root = Path(__file__).resolve().parent
rows = json.loads((root / "observation.json").read_text())
assert len(rows) == 5
fig, ax = plt.subplots(figsize=(8.4, 7.1))
matrix = np.full((6, 6), np.nan)
for row in rows:
    matrix[row["challenger"], row["solver"]] = 100 * row["modal_agreement"]
cmap = plt.get_cmap("YlGnBu").copy()
cmap.set_bad("#f1f5f9")
image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=100)
for i in range(5):
    ax.add_patch(Rectangle((i-.47, i-.47), .94, .94, fill=False,
                           lw=1.3, ls="--", edgecolor="#64748b"))
for a, b in zip(rows, rows[1:]):
    ax.annotate("", xy=(b["solver"], b["challenger"]),
                xytext=(a["solver"], a["challenger"]),
                arrowprops=dict(arrowstyle="-|>", color="#be4e18", lw=2,
                                shrinkA=21, shrinkB=21))
for row in rows:
    value = row["modal_agreement"]
    ax.text(row["solver"], row["challenger"], f"{value:.0%}", ha="center",
            va="center", weight="bold", color="white" if value > .63 else "#152238")
ax.set(xticks=range(6), yticks=range(6), xlabel="Solver update index",
       ylabel="Challenger update index")
ax.xaxis.tick_top()
ax.xaxis.set_label_position("top")
fig.suptitle("R-Zero: random four-move training path", fontsize=19, y=.98)
fig.colorbar(image, ax=ax, label="Modal-answer agreement (%)", shrink=.86)
fig.text(.12, .035, "Orange arrows: sampled path. Dashed cells: standard diagonal route.\n"
         "Gray cells are unobserved. Each observed pair: 20 questions × 10 answers.", fontsize=10)
fig.tight_layout(rect=(0,.09,1,.92))
fig.savefig(root / "heatmap.png", dpi=170, facecolor="white")
