"""Plot each Challenger's disagreement–difficulty relationship independently."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import spearmanr

root = Path(__file__).resolve().parent
with (root / "training_difficulty_100.jsonl").open() as stream:
    labels = [json.loads(line) for line in stream]

plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold"})
fig = plt.figure(figsize=(12, 8.9), facecolor="white")
grid = fig.add_gridspec(2, 6, left=.085, right=.98, bottom=.16, top=.88,
                        hspace=.37, wspace=.95)
positions = [(0, 0), (0, 2), (0, 4), (1, 1), (1, 3)]
colors = ["#316997", "#a35a31", "#08745f", "#8159a0", "#4a6170"]
rng = np.random.default_rng(319)
summary = []

for i, ((row, col), color) in enumerate(zip(positions, colors, strict=True), 1):
    ax = fig.add_subplot(grid[row, col:col + 2])
    candidates = json.loads((root / f"round{i}/candidates.json").read_text())
    pairs = []
    for label in labels:
        if label["round"] != i or label["difficulty"] <= 0:
            continue
        candidate = candidates[label["index"]]
        assert candidate["retained"]
        assert candidate["question"] == label["question"]
        pairs.append(((10 - candidate["votes"]) / 10, label["difficulty"] / 100))
    x, y = np.asarray(pairs).T
    rho = float(spearmanr(x, y).statistic)
    slope, intercept = np.polyfit(x, y, 1)
    support = np.array([x.min(), x.max()])
    ax.plot([0, 1], [0, 1], color="#a3adb6", linestyle="--", linewidth=1.25)
    ax.scatter(x + rng.uniform(-.015, .015, len(x)), y, s=36, color=color,
               alpha=.72, edgecolor="white", linewidth=.45, zorder=3)
    ax.plot(support, intercept + slope * support, color="#172b3a", linewidth=2.2,
            zorder=4)
    ax.set_title(f"C{i}", loc="left", color=color, fontsize=15, pad=12)
    ax.text(1, 1.04, f"n = {len(x)}    Spearman ρ = {rho:+.2f}",
            transform=ax.transAxes, ha="right", fontsize=9, color="#394e5b")
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=np.arange(0, 1.01, .2),
           yticks=np.arange(0, 1.01, .2))
    ax.set_aspect("equal", adjustable="box")
    ax.grid(color="#e5e9ed", linewidth=.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#aab4bc")
    ax.tick_params(length=3, color="#aab4bc", labelsize=9)
    summary.append(dict(challenger=i, n=len(x), spearman=rho,
                        slope=float(slope), intercept=float(intercept)))

assert sum(item["n"] for item in summary) == 127
fig.suptitle("Answer disagreement vs. Luna difficulty", y=.977,
             fontsize=19, weight="bold", color="#172b3a")
fig.text(.5, .934, "Each Challenger has its own observations, fit, and correlation",
         ha="center", fontsize=11, color="#526572")
fig.text(.5, .105, "Answer disagreement  (1 − modal answer share)", ha="center", fontsize=11)
fig.text(.021, .51, "Luna difficulty  (score ÷ 100)", va="center", rotation=90, fontsize=11)
fig.legend(handles=[
    Line2D([], [], marker="o", color="#60788a", linestyle="none", markersize=6,
           label="One question"),
    Line2D([], [], color="#172b3a", linewidth=2.2, label="Within-Challenger linear fit"),
    Line2D([], [], color="#a3adb6", linestyle="--", label="Reference  y = x"),
], loc="lower center", bbox_to_anchor=(.5, .043), ncol=3, frameon=False, fontsize=10)
fig.text(.5, .019, "Small horizontal jitter separates overlapping points. Fits and correlations use original values.",
         ha="center", fontsize=9, color="#526572")
for extension in ("png", "pdf"):
    fig.savefig(root / f"disagreement_difficulty_by_challenger.{extension}", dpi=220)
(root / "disagreement_difficulty_by_challenger.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary))
