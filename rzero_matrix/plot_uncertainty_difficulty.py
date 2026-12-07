"""Compare Solver disagreement and independently rated difficulty."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.stats import rankdata, spearmanr

root = Path(__file__).resolve().parent
rows = [json.loads(line) for line in (root / "training_difficulty_100.jsonl").open()]
for i in range(1, 6):
    candidates = json.loads((root / f"round{i}/candidates.json").read_text())
    for row in (row for row in rows if row["round"] == i):
        candidate = candidates[row["index"]]
        assert candidate["retained"] and candidate["question"] == row["question"]
        row["votes"] = candidate["votes"]
        row["uncertainty"] = 1 - abs(candidate["votes"] - 5) / 5
assert len(rows) == 176
valid = [row for row in rows if row["difficulty"] > 0]
x = np.array([row["uncertainty"] for row in valid])
y = np.array([row["difficulty"] for row in valid])
rounds = np.array([row["round"] for row in valid])
groups = [np.flatnonzero(rounds == i) for i in range(1, 6)]

def within_ranks(values):
    ranks = np.empty_like(values, dtype=float)
    for group in groups:
        ranks[group] = rankdata(values[group])
        ranks[group] -= ranks[group].mean()
    return ranks

rng = np.random.default_rng(2419)
a, b = within_ranks(x), within_ranks(y)
denom = np.linalg.norm(a) * np.linalg.norm(b)
observed = float(a @ b / denom)
extreme = 0
for _ in range(10000):
    shuffled = b.copy()
    for group in groups:
        shuffled[group] = rng.permutation(b[group])
    extreme += abs(a @ shuffled / denom) >= abs(observed)
permutation_p = (extreme + 1) / 10001
levels = sorted(set(row["uncertainty"] for row in rows))
fig, (ax, side) = plt.subplots(1, 2, figsize=(10.8, 5.2), layout="constrained",
                              gridspec_kw={"width_ratios": [1.35, 1]})
colors = ["#4779a7", "#c16a32", "#25816e", "#9463a9", "#3c4650"]
for i, color in enumerate(colors, 1):
    idx = rounds == i
    ax.scatter(x[idx] + rng.uniform(-.027, .027, idx.sum()), y[idx], s=25,
               alpha=.68, color=color, label=f"C{i}", edgecolors="none")
summary = []
for level in levels:
    group = [row for row in rows if row["uncertainty"] == level]
    scores = [row["difficulty"] for row in group if row["difficulty"] > 0]
    invalid = sum(row["difficulty"] == 0 for row in group)
    unknown = sum(row["difficulty"] == -1 for row in group)
    median = float(np.median(scores))
    summary.append(dict(uncertainty=level, n=len(group), valid=len(scores), invalid=invalid,
                        unknown=unknown, median=median, min=min(scores), max=max(scores)))
ax.plot(levels, [row["median"] for row in summary], color="#111827", marker="_",
        markersize=15, linestyle="--", linewidth=1.5, label="Median", zorder=4)
ax.set(title="A. Valid questions", xlabel="Solver uncertainty", ylabel="Luna difficulty (1–100)",
       xticks=levels, xlim=(.52, 1.08), ylim=(0, 105))
ax.legend(loc="upper left", ncols=3, frameon=False, fontsize=8)
for level, row in zip(levels, summary, strict=True):
    side.bar(level, row["invalid"]/row["n"], width=.105, color="#b86542")
    side.text(level, row["invalid"]/row["n"] + .018, f'{row["invalid"]}/{row["n"]}',
              ha="center", fontsize=9)
side.set(title="B. Invalid questions", xlabel="Solver uncertainty",
         ylabel="Share of all training questions", xticks=levels, xlim=(.52, 1.08),
         ylim=(0, max(row["invalid"]/row["n"] for row in summary) + .13))
side.yaxis.set_major_formatter(PercentFormatter(1))
for panel in (ax, side):
    panel.grid(axis="y", alpha=.22)
    panel.set_axisbelow(True)
    panel.spines[["top", "right"]].set_visible(False)
fig.suptitle("R-Zero training questions: uncertainty vs. difficulty", fontsize=16, weight="bold")
fig.savefig(root / "uncertainty_vs_difficulty.png", dpi=220)
fig.savefig(root / "uncertainty_vs_difficulty.pdf")
result = dict(by_uncertainty=summary, pooled_spearman=float(spearmanr(x, y).statistic),
              within_round_rank_correlation=observed, stratified_permutation_p=permutation_p,
              per_round=[dict(round=i, n=len(group), spearman=float(spearmanr(x[group], y[group]).statistic))
                         for i, group in enumerate(groups, 1)])
(root / "uncertainty_vs_difficulty.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
