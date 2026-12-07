"""Draw count histograms on aligned Luna difficulty axes."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

root = Path(__file__).resolve().parent
with (root / "training_difficulty_100.jsonl").open() as stream:
    rows = [json.loads(line) for line in stream]
fig, axes = plt.subplots(5, 1, figsize=(8.4, 8.4), sharex=True, sharey=True,
                         layout="constrained")
edges = np.linspace(.5, 100.5, 11)
summary = []
for i, (ax, color) in enumerate(zip(axes, ["#4779a7", "#c16a32", "#25816e", "#9463a9", "#3c4650"], strict=True), 1):
    scores = [row["difficulty"] for row in rows if row["round"] == i]
    valid = [score for score in scores if score > 0]
    counts, _ = np.histogram(valid, bins=edges)
    summary.append(dict(round=i, total=len(scores), invalid=scores.count(0),
                        uncertain=scores.count(-1), counts=counts.tolist(),
                        median=float(np.median(valid))))
    bars = ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge",
                  color=color, edgecolor="white", linewidth=1.1, zorder=3)
    ax.bar_label(bars, labels=[str(n) if n else "" for n in counts], padding=2, fontsize=8)
    ax.set_ylabel(f"C{i}", rotation=0, labelpad=14, weight="bold")
    ax.set_title(f"{len(valid)} rated / {len(scores)} training questions", loc="right", fontsize=9)
    ax.grid(axis="y", alpha=.22, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.set_axisbelow(True)
axes[-1].set_xticks([.5, 10.5, 20.5, 30.5, 40.5, 50.5, 60.5, 70.5, 80.5, 90.5, 100.5],
                   ["0", "10", "20", "30", "40", "50", "60", "70", "80", "90", "100"])
axes[-1].set_xlim(.5, 100.5)
axes[-1].set_ylim(0, max(max(row["counts"]) for row in summary) + 3)
axes[-1].set_xlabel("GPT-5.6 Luna difficulty score  |  Easy to hard")
fig.supylabel("Question count")
fig.suptitle("Difficulty of R-Zero Solver training questions", fontsize=16, weight="bold")
fig.savefig(root / "training_difficulty_100.png", dpi=220)
fig.savefig(root / "training_difficulty_100.pdf")
(root / "training_difficulty_100_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary))
