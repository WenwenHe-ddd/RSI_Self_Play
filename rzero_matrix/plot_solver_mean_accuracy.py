"""Plot mean holdout accuracy across C1–C5 for every Solver checkpoint."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np

root = Path(__file__).resolve().parent
source = json.loads((root / 'luna_ciao_with_s0.json').read_text())
solvers = source['solver_rows']
accuracy = np.asarray(source['accuracy'], dtype=float)
correct = np.asarray(source['correct_counts'], dtype=int)
assert accuracy.shape == correct.shape == (6, 5)
assert np.allclose(accuracy, correct / source['questions_per_cell'])
means = accuracy.mean(axis=1)
assert np.allclose(means, source['mean_accuracy'])
assert np.allclose(means, correct.sum(axis=1) / 2500)

fig, ax = plt.subplots(figsize=(8.6, 5.1), layout='constrained')
x = np.arange(len(solvers))
y = 100 * means
ax.plot(x, y, color='#286b8c', linewidth=2.5, marker='o', markersize=8,
        markeredgecolor='white', markeredgewidth=1.2, zorder=3)
for position, value in zip(x, y, strict=True):
    ax.annotate(f'{value:.2f}%', (position, value), xytext=(0, 12),
                textcoords='offset points', ha='center', fontsize=11,
                fontweight='bold', color='#1c465c')
ax.set_xticks(x, ['S0 (Base)', *solvers[1:]])
ax.set(xlim=(-.35, 5.35), ylim=(50, 54), xlabel='Solver checkpoint',
       ylabel='Mean accuracy across C1–C5 (%)')
ax.yaxis.set_major_locator(MultipleLocator(.5))
ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=1))
ax.grid(axis='y', color='#dde5ea', linewidth=.8)
ax.set_axisbelow(True)
ax.spines[['top', 'right']].set_visible(False)
ax.spines[['bottom', 'left']].set_color('#aab7bf')
ax.tick_params(axis='both', labelsize=10, color='#aab7bf')
ax.set_title('Mean accuracy across Challenger test sets', loc='left',
             fontsize=17, fontweight='bold', pad=16)
fig.supxlabel('Same 2,500 held-out questions per Solver  ·  GPT-5.6 Luna labels\n'
              'Equal weight for C1–C5  ·  Y-axis displayed from 50% to 54%',
              fontsize=9, color='#526572')
for extension in ('png', 'pdf'):
    fig.savefig(root / f'solver_mean_accuracy.{extension}', dpi=220,
                bbox_inches='tight', pad_inches=.15)
for solver, count, mean in zip(solvers, correct.sum(axis=1), means, strict=True):
    print(f'{solver}: {count}/2500 = {100 * mean:.2f}%')
