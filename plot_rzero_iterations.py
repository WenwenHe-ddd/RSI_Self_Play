"""Plot pooled training and independent test accuracy for each Solver."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from run_rzero import answer_key

root = Path("rzero500_4gpu")
crossplay = root / "crossplay"
out = crossplay / "training_eval"
train_counts = np.zeros((6, 5), dtype=int)
train_sizes = []
for i in range(1, 6):
    rows = json.loads((root / f"round{i}/candidates.json").read_text())
    labels = {f"T{i}-{k:04}": answer_key(r"\boxed{" + row["label"].replace(",", "") + "}")
              for k, row in enumerate(rows) if row["retained"]}
    if None in labels.values():
        raise ValueError(f"Missing training label in T{i}")
    train_sizes.append(len(labels))
    for s in range(6):
        samples = json.loads((out / f"T{i}_S{s}.json").read_text())
        if [row["id"] for row in samples] != list(labels):
            raise ValueError(f"Incomplete or mismatched predictions for T{i}/S{s}")
        train_counts[s, i - 1] = sum(
            answer_key(row["raw"].replace(",", "")) == labels[row["id"]] for row in samples
        )

ciao = json.loads((crossplay / "ciao.json").read_text())
test_counts = np.asarray(ciao["correct"])
test_sizes = ciao["graded_per_challenger"]
train_accuracy = train_counts.sum(axis=1) / sum(train_sizes)
test_accuracy = test_counts.sum(axis=1) / sum(test_sizes)
summary = dict(
    train=dict(label_source="R-Zero training pseudo-labels", groups=train_sizes,
               correct=train_counts.tolist(), pooled_accuracy=train_accuracy.tolist()),
    test=dict(label_source=ciao["label_model"], groups=test_sizes,
              correct=test_counts.tolist(), pooled_accuracy=test_accuracy.tolist()),
)
(out / "iteration_accuracy.json").write_text(json.dumps(summary, indent=2) + "\n")
with (out / "iteration_accuracy.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["solver_iteration", "train_correct", "train_total", "train_accuracy_percent",
                     "test_correct", "test_total", "test_accuracy_percent"])
    for s in range(6):
        writer.writerow([s, train_counts[s].sum(), sum(train_sizes), f"{train_accuracy[s] * 100:.2f}",
                         test_counts[s].sum(), sum(test_sizes), f"{test_accuracy[s] * 100:.2f}"])

fig, ax = plt.subplots(figsize=(8.4, 4.9), layout="constrained")
series = (
    (train_accuracy, "#2458a6", "o", f"Training pool · {sum(train_sizes):,} items"),
    (test_accuracy, "#ae4c27", "s", f"Held-out test pool · {sum(test_sizes):,} items"),
)
for values, color, marker, label in series:
    ax.plot(range(6), values, color=color, marker=marker, linewidth=2.2, label=label)
    for i, value in enumerate(values):
        ax.annotate(f"{value:.1%}", (i, value), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=9, color=color)
ax.set_title("R-Zero accuracy across Solver iterations", loc="left", fontweight="bold")
ax.set_xlabel("Solver iteration")
ax.set_ylabel("Accuracy")
ax.set_xticks(range(6), ["0 (Base)", "1", "2", "3", "4", "5"])
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
ax.grid(axis="y", alpha=.25)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.17), frameon=False, ncol=2)
ax.margins(x=.07, y=.25)
fig.savefig(out / "iteration_accuracy.png", dpi=220)
fig.savefig(out / "iteration_accuracy.pdf")
