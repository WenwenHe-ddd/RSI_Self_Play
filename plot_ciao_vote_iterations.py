"""Render the paired CIAO matrices through the latest completed round."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("ciao_vote_ab")
first = json.loads((ROOT / "ciao.json").read_text())
baseline = np.asarray(first["accuracy_percent"][0])
results = [first]
for iteration in range(2, 6):
    directory = ROOT / f"round{iteration}"
    if not (directory / "ciao.pdf").is_file():
        break
    result = json.loads((directory / "ciao.json").read_text())
    assert result["challenger_columns"] == first["challenger_columns"]
    assert result["graded_per_challenger"] == first["graded_per_challenger"]
    assert np.array_equal(result["accuracy_percent"][0], baseline)
    results.append(result)

solver = np.asarray([baseline, *(r["accuracy_percent"][1] for r in results)])
challenger = np.asarray([baseline, *(r["accuracy_percent"][2] for r in results)])
delta = challenger - solver
sizes = first["graded_per_challenger"]
columns = first["challenger_columns"]
ticks = [f"{c}\nn={n}" for c, n in zip(columns, sizes, strict=True)]
rows = ["S0 (Base)", *(f"S{i}" for i in range(1, len(results) + 1))]
fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), layout="constrained", sharey=True)
low = min(solver.min(), challenger.min())
high = max(solver.max(), challenger.max())
span = max(1, np.abs(delta).max())
for index, (ax, matrix, title) in enumerate(zip(
    axes, (solver, challenger, delta),
    ("Solver vote", "Challenger vote", "Challenger − Solver"), strict=True,
)):
    difference = index == 2
    image = ax.imshow(matrix, aspect="auto", cmap="RdBu" if difference else "Blues",
                      vmin=-span if difference else low, vmax=span if difference else high)
    ax.set_title(title)
    ax.set_xticks(range(len(ticks)), ticks)
    ax.set_yticks(range(len(rows)), rows)
    for row, col in np.ndindex(matrix.shape):
        value = matrix[row, col]
        white = abs(value) / span > .65 if difference else image.norm(value) > .55
        ax.text(col, row, f"{value:+.1f}" if difference else f"{value:.1f}%",
                ha="center", va="center", color="white" if white else "#13283d", fontsize=9)
    if index:
        fig.colorbar(image, ax=axes[:2] if index == 1 else ax,
                     label="Difference (pp)" if difference else "Accuracy (%)", shrink=.85)
fig.suptitle(f"CIAO · Pseudo-label voting through iteration {len(results)}",
             fontweight="bold")
for extension in ("png", "pdf"):
    fig.savefig(ROOT / f"ciao_iterations.{extension}", dpi=220)
(ROOT / "ciao_iterations.json").write_text(json.dumps(dict(
    challenger_columns=columns, graded_per_challenger=sizes, solver_rows=rows,
    solver_vote_percent=solver.tolist(), challenger_vote_percent=challenger.tolist(),
    challenger_minus_solver_pp=delta.tolist(),
    macro_delta_pp=delta.mean(axis=1).tolist(),
), indent=2) + "\n")
