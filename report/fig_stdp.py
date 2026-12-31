"""Figure: unsupervised STDP comparison model (exploratory), STDP connection value per display."""
from pathlib import Path

import numpy as np
import pandas as pd

from fig_common import BLUE, COL, GRID, INK2, plt

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / 'figures'
RUN = ROOT / 'experiments/code/replication_index/out'
idx = pd.read_csv(ROOT / 'output/features/index.csv')
cond = np.asarray(idx.condition.values, dtype=object)
disp = [('full_body', 'Full body'), ('upper_limb', 'Upper limb'), ('detached_hand_silhouette', 'Detached hand'),
        ('hand_stub', 'Hand stub'), ('hand_gap_stub', 'Gap stub'), ('window_arm', 'Arm window'), ('window_hand', 'Hand window')]
fig, ax = plt.subplots(figsize=(COL, 2.1))
x = np.array([0, 1, 2, 3.5, 4.5, 6, 7])
for off, (variant, label, color, marker) in zip((-0.17, 0.17), [('v1', 'Learned with STDP', BLUE, 'o'),
                                                                 ('rule', 'Connection rule', INK2, 's')]):
    z = np.load(RUN / f'participants_{variant}.npz')
    vals = np.array([[z['a'][p][cond[z['test'][p]] == c].mean() for p in range(len(z['test']))] for c, _ in disp])
    ax.scatter(np.repeat(x + off, vals.shape[1]) + np.random.default_rng(0).uniform(-0.06, 0.06, vals.size),
               vals.ravel(), s=3, color=color, alpha=0.5, lw=0)
    ax.plot(x + off, vals.mean(1), marker=marker, ls='', color=color, ms=5, mec='white', mew=0.8, label=label)
    print(variant, dict(zip([d for _, d in disp], vals.mean(1).round(2))))
for s in (2.75, 5.25):
    ax.axvline(s, color=GRID, lw=0.8)
ax.set_xticks(x, [d for _, d in disp], rotation=35, ha='right', rotation_mode='anchor')
ax.set_ylabel('Connection value')
ax.set_ylim(-0.05, 1.05)
ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handletextpad=0.2, columnspacing=1.0)
fig.savefig(OUT / 'fig_stdp.pdf'); fig.savefig(OUT / 'fig_stdp.png', dpi=200)
