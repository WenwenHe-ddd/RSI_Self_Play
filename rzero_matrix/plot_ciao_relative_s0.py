"""Plot accuracy changes relative to S0 separately for each Challenger column."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

ROOT = Path(__file__).resolve().parent
source = json.loads((ROOT / 'luna_ciao_with_s0.json').read_text())
counts = np.asarray(source['correct_counts'], dtype=int)
questions = source['questions_per_cell']
accuracy = np.asarray(source['accuracy'])
assert counts.shape == (6, 5)
assert np.array_equal(counts / questions, accuracy)
assert source['solver_rows'][0] == 'S0'
difference = (counts - counts[0:1, :]) * 100.0 / questions
assert np.all(difference[0] == 0)
assert np.allclose(difference, (accuracy - accuracy[0:1, :]) * 100)

summary = dict(
    solver_rows=source['solver_rows'],
    challenger_columns=source['challenger_columns'],
    baseline='S0 accuracy on the same Challenger column',
    units='percentage points',
    baseline_accuracy=accuracy[0].tolist(),
    difference_percentage_points=difference.tolist(),
    mean_difference_percentage_points=difference.mean(axis=1).tolist(),
    questions_per_cell=questions,
)
(ROOT / 'luna_ciao_relative_s0.json').write_text(json.dumps(summary, indent=2) + '\n')
with (ROOT / 'luna_ciao_relative_s0.csv').open('w', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(['Solver', *source['challenger_columns'], 'Mean change (pp)'])
    for name, row in zip(source['solver_rows'], difference, strict=True):
        writer.writerow([name, *[f'{value:.1f}' for value in row], f'{row.mean():.2f}'])

# An odd number of colors places pure white exactly at the midpoint.
cmap = LinearSegmentedColormap.from_list('loss_white_gain', ['#b2182b', '#ffffff', '#2166ac'], N=257)
limit = max(1, float(np.ceil(np.abs(difference).max())))
norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
assert np.allclose(cmap(norm(0)), (1, 1, 1, 1))

fig, ax = plt.subplots(figsize=(8, 8.5), layout='constrained')
heatmap = ax.imshow(difference, cmap=cmap, norm=norm)
ax.set_title('R-Zero accuracy change relative to S0', loc='left', fontsize=17, weight='bold', pad=18)
ax.set_xticks(range(5), [f'{name}\nS0 = {value:.1%}'
                       for name, value in zip(source['challenger_columns'], accuracy[0], strict=True)])
ax.set_yticks(range(6), ['S0 (Base)', *source['solver_rows'][1:]])
ax.set_xlabel('Challenger checkpoint', labelpad=12)
ax.set_ylabel('Solver checkpoint', labelpad=10)
ax.set_xticks(np.arange(-.5, 5, 1), minor=True)
ax.set_yticks(np.arange(-.5, 6, 1), minor=True)
ax.grid(which='minor', color='#e0e5e9', linewidth=.9)
ax.axhline(.5, color='#687b8b', linewidth=1.3)
ax.tick_params(which='both', length=0, pad=8)
for spine in ax.spines.values():
    spine.set_visible(False)
for row, col in np.ndindex(difference.shape):
    value = difference[row, col]
    r, g, b, _ = cmap(norm(value))
    foreground = 'white' if .2126 * r + .7152 * g + .0722 * b < .48 else '#193044'
    label = '0.0' if value == 0 else f'{value:+.1f}'
    ax.text(col, row, label, ha='center', va='center', color=foreground,
            fontsize=14, weight='bold' if row == 0 else 'normal')
bar = fig.colorbar(heatmap, ax=ax, fraction=.045, pad=.045, ticks=np.arange(-limit, limit + .1, 1))
bar.set_label('Accuracy change (percentage points)', labelpad=10)
bar.outline.set_visible(False)
fig.supxlabel('Each cell subtracts S0 accuracy on the same 500 questions\n'
              'Blue = improvement  ·  White = zero change  ·  Red = decline',
              fontsize=10, color='#33475a')
for extension in ('png', 'pdf'):
    fig.savefig(ROOT / f'luna_ciao_relative_s0.{extension}', dpi=220,
                bbox_inches='tight', pad_inches=.15)
print(json.dumps(summary))
