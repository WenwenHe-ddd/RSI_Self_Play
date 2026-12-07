"""Create the six-by-five CIAO plot with the base model in the first row."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent
counts = np.zeros((6, 5), dtype=int)
for i in range(1, 6):
    directory = ROOT / f'round{i}'
    original = json.loads((directory / 'holdout_luna_scored.json').read_text())
    extended = json.loads((directory / 'holdout_luna_scored_with_s0.json').read_text())
    assert len(original) == len(extended) == 500
    for old, new in zip(original, extended, strict=True):
        assert (old['id'], old['question'], old['answer']) == (new['id'], new['question'], new['answer'])
        assert set(new['solvers']) == {'0', '1', '2', '3', '4', '5'}
        for j in range(1, 6):
            assert old['solvers'][str(j)] == new['solvers'][str(j)]
        for j in range(6):
            counts[j, i - 1] += int(new['solvers'][str(j)]['correct'])
accuracy = counts / 500
previous = np.asarray(json.loads((ROOT / 'luna_analysis.json').read_text())['matrix'])
assert np.array_equal(accuracy[1:].T, previous)
summary = dict(solver_rows=[f'S{i}' for i in range(6)],
               challenger_columns=[f'C{i}' for i in range(1, 6)],
               questions_per_cell=500, correct_counts=counts.tolist(),
               accuracy=accuracy.tolist(), mean_accuracy=accuracy.mean(axis=1).tolist(),
               s1_minus_s0_percentage_points=((accuracy[1] - accuracy[0]) * 100).tolist(),
               label_model='gpt-5.6-luna', decoding='greedy',
               scoring='run_rzero.answer_key exact match after normalization')
(ROOT / 'luna_ciao_with_s0.json').write_text(json.dumps(summary, indent=2) + '\n')
with (ROOT / 'luna_ciao_with_s0.csv').open('w', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(['Solver', *summary['challenger_columns'], 'Mean'])
    for i in range(6):
        writer.writerow([f'S{i}', *[f'{value:.4f}' for value in accuracy[i]],
                         f'{accuracy[i].mean():.4f}'])

percent = accuracy * 100
lower = min(48, np.floor(percent.min()))
upper = max(55, np.ceil(percent.max()))
norm = Normalize(lower, upper)
cmap = plt.get_cmap('Blues')
fig, ax = plt.subplots(figsize=(7.6, 8.2), layout='constrained')
image = ax.imshow(percent, cmap=cmap, norm=norm)
ax.set_title('R-Zero CIAO with the base-model baseline', loc='left',
             fontsize=16, fontweight='bold', pad=17)
ax.set_xticks(range(5), summary['challenger_columns'])
ax.set_yticks(range(6), ['S0 (Base)', 'S1', 'S2', 'S3', 'S4', 'S5'])
ax.set_xlabel('Challenger checkpoint', labelpad=10)
ax.set_ylabel('Solver checkpoint', labelpad=10)
ax.set_xticks(np.arange(-.5, 5, 1), minor=True)
ax.set_yticks(np.arange(-.5, 6, 1), minor=True)
ax.grid(which='minor', color='white', linewidth=2)
ax.axhline(.5, color='#647789', linewidth=1.3)
ax.tick_params(which='both', length=0, pad=8)
for spine in ax.spines.values():
    spine.set_visible(False)
for row, col in np.ndindex(percent.shape):
    value = percent[row, col]
    r, g, b, _ = cmap(norm(value))
    color = 'white' if .2126 * r + .7152 * g + .0722 * b < .48 else '#13283d'
    same_round = row == col + 1
    ax.text(col, row, f'{value:.1f}%', ha='center', va='center', color=color,
            fontsize=12, fontweight='bold' if same_round or row == 0 else 'normal')
    if same_round:
        ax.add_patch(Rectangle((col - .46, row - .46), .92, .92, fill=False,
                              edgecolor='#e29c36', linewidth=2))
step = 1 if upper - lower <= 10 else 2
bar = fig.colorbar(image, ax=ax, fraction=.045, pad=.045,
                   ticks=np.arange(lower, upper + .1, step))
bar.set_label('Solver accuracy (%)')
bar.outline.set_visible(False)
fig.supxlabel('500 identical held-out questions per Challenger for all six Solvers\n'
              'GPT-5.6 Luna labels  ·  Greedy decoding  ·  Gold outline indicates the same round',
              fontsize=9, color='#33475a')
fig.savefig(ROOT / 'luna_ciao_with_s0.png', dpi=220, bbox_inches='tight', pad_inches=.15)
fig.savefig(ROOT / 'luna_ciao_with_s0.pdf', bbox_inches='tight', pad_inches=.15)
print(json.dumps(summary), flush=True)
