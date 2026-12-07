"""Expose cross-Challenger differences at identical modal vote counts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

root = Path(__file__).resolve().parent
rows = [json.loads(line) for line in (root / "training_difficulty_100.jsonl").open()]
rng = np.random.default_rng(42)
fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.3), sharex=True, sharey=True,
                         layout="constrained")
colors = ["#316997", "#9b542e", "#08745f", "#8159a0", "#4a515a"]
summary = []
for i, (ax, color) in enumerate(zip(axes.flat[:5], colors, strict=True), 1):
    candidates = json.loads((root / f"round{i}/candidates.json").read_text())
    groups = {vote: [] for vote in range(3, 8)}
    for row in (r for r in rows if r["round"] == i):
        item = candidates[row["index"]]
        assert item["retained"] and item["question"] == row["question"]
        groups[item["votes"]].append(row["difficulty"])
    cells = []
    for votes, scores in groups.items():
        rated = np.array([score for score in scores if score > 0])
        median = float(np.median(rated)) if rated.size else None
        cells.append(dict(votes=votes, rated=len(rated), total=len(scores), median=median))
        ax.scatter(votes + rng.uniform(-.17, .17, size=len(rated)), rated,
                   color=color, alpha=.44, s=25, linewidths=0)
        if median is not None:
            ax.hlines(median, votes - .23, votes + .23, color=color, linewidth=2.7)
        ax.text(votes, 103, str(len(rated)), ha="center", color="#525d68", fontsize=8)
    valid = [(v, s) for v, scores in groups.items() for s in scores if s > 0]
    rho = float(spearmanr(*zip(*valid)).statistic)
    summary.append(dict(challenger=i, spearman=rho, cells=cells))
    ax.set_title(f"C{i}    Spearman ρ = {rho:+.2f}", loc="left", color=color, fontweight="bold")
compare = axes.flat[5]
for row, color in zip(summary, colors, strict=True):
    compare.plot(range(3, 8), [cell["median"] if cell["median"] is not None else np.nan
                               for cell in row["cells"]], color=color, marker="o", linewidth=1.7,
                 label=f"C{row['challenger']}")
compare.legend(ncols=3, fontsize=8, frameon=False, loc="upper right")
compare.set_title("Across Challengers  |  Median difficulty", loc="left", fontweight="bold", fontsize=10)
for ax in axes.flat:
    ax.set(xticks=list(range(3, 8)), xlim=(2.55, 7.45), ylim=(0, 110),
           yticks=[0, 25, 50, 75, 100])
    ax.grid(axis="y", color="#d9dfe5", linewidth=.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Does the same Solver agreement imply the same difficulty?",
             fontsize=17, weight="bold")
fig.supxlabel("Answer agreement  |  Occurrences of the modal answer in 10 Solver attempts\n"
              "Dots = individual questions  ·  Horizontal bars = medians  ·  Top numbers = rated questions per bin",
              fontsize=10)
fig.supylabel("Luna difficulty (1–100)")
for ext in ("png", "pdf"):
    fig.savefig(root / f"challenger_agreement_difficulty.{ext}", dpi=220)
(root / "challenger_agreement_difficulty.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary))
