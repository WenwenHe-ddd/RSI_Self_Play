"""Plot the ordinal difficulty profiles and retain their denominators."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

root = Path(__file__).resolve().parent
with (root / "training_difficulty.jsonl").open() as stream:
    rows = [json.loads(line) for line in stream]
summary = []
for i in range(1, 6):
    scores = [row["difficulty"] for row in rows if row["round"] == i]
    counts = [scores.count(level) for level in range(1, 6)]
    summary.append(dict(round=i, total=len(scores), counts=counts,
                        invalid=scores.count(0), uncertain=scores.count(-1)))

fig, ax = plt.subplots(figsize=(8.5, 5.3), layout="constrained")
colors = ["#4779a7", "#c16a32", "#25816e", "#9463a9", "#3c4650"]
for row, color, marker in zip(summary, colors, "osD^P", strict=True):
    counts = row["counts"]
    total = sum(counts)
    ax.plot(range(1, 6), np.array(counts) / total, marker=marker, color=color,
            linewidth=2, markersize=7, label=f"C{row['round']}  ({total}/{row['total']})")
ax.set_title("Difficulty of R-Zero Solver training questions", loc="left",
             fontsize=17, fontweight="bold", pad=13)
ax.set_xticks(range(1, 6), ["1\nDirect", "2\nRoutine", "3\nNon-obvious",
                           "4\nAdvanced", "5\nExceptional"])
ax.set_xlabel("GPT-5.6 Luna difficulty rating")
ax.set_ylabel("Share of rated, well-posed questions")
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.set_ylim(bottom=0)
ax.grid(axis="y", alpha=.22)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(title="Rated / training total", frameon=False)
fig.savefig(root / "training_difficulty.png", dpi=220)
fig.savefig(root / "training_difficulty.pdf")
(root / "training_difficulty_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary))
