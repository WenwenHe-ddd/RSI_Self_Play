import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Polygon, Rectangle

root = Path(__file__).resolve().parent
paths = {
    "Random path": json.loads((root / "observation.json").read_text()),
    "R-Zero diagonal": json.loads((root.parent / "rzero_path" / "diagonal" / "observation.json").read_text()),
}
assert all(len(rows) == 5 and all(r["candidates"] == 20 for r in rows) for rows in paths.values())
cells = {}
for name, rows in paths.items():
    for row in rows:
        cells.setdefault((row["solver"], row["challenger"]), {})[name] = 100 * row["modal_agreement"]
fig, ax = plt.subplots(figsize=(8.7, 7.3))
cmap = plt.get_cmap("YlGnBu")
norm = Normalize(0, 60)
for i in range(6):
    for j in range(6):
        ax.add_patch(Rectangle((j-.5, i-.5), 1, 1, facecolor="#edf2f7", edgecolor="white"))
for (x, y), data in cells.items():
    split = len(data) == 2
    for name, value in data.items():
        diagonal = name == "R-Zero diagonal"
        if split:
            corners = ([(x-.5, y-.5), (x+.5, y-.5), (x-.5, y+.5)] if diagonal else
                       [(x+.5, y-.5), (x+.5, y+.5), (x-.5, y+.5)])
            ax.add_patch(Polygon(corners, facecolor=cmap(norm(value)), edgecolor="white"))
        else:
            ax.add_patch(Rectangle((x-.5, y-.5), 1, 1, facecolor=cmap(norm(value)), edgecolor="white"))
        offset = (-.18 if diagonal else .18) if split else 0
        ax.text(x+offset, y+offset, f"{value:.1f}%", ha="center", va="center",
                color="white" if value > 38 else "#142336", fontsize=10, weight="bold", zorder=5)
for name, rows in paths.items():
    diagonal = name == "R-Zero diagonal"
    offset = -.23 if diagonal else .23
    color = "#334155" if diagonal else "#b64913"
    for a, b in zip(rows, rows[1:]):
        ax.annotate("", xy=(b["solver"]+offset,b["challenger"]-offset),
                    xytext=(a["solver"]+offset,a["challenger"]-offset),
                    arrowprops=dict(arrowstyle="-|>", lw=1.65, color=color,
                                    linestyle="--" if diagonal else "-", shrinkA=26, shrinkB=26))
ax.set(xlim=(-.5,5.5), ylim=(5.5,-.5), xticks=range(6), yticks=range(6),
       xlabel="Solver update index", ylabel="Challenger update index", aspect="equal")
ax.xaxis.tick_top()
ax.xaxis.set_label_position("top")
fig.suptitle("R-Zero: diagonal and random training paths", fontsize=18)
fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
             label="Modal-answer agreement (%)", shrink=.85)
fig.text(.10,.04,"Dashed gray: R-Zero diagonal. Orange: random path.\n"
         "Split cells: diagonal top-left, random bottom-right. Each pair: 20 questions × 10 answers.",
         fontsize=10)
fig.tight_layout(rect=(0,.10,1,.94))
fig.savefig(root / "heatmap_with_diagonal.png", dpi=170, facecolor="white")
