"""Figure: Gate 1 movement signal per display for each representation (training-free baselines)."""
from pathlib import Path

import pandas as pd

from fig_common import AQUA, BLUE, COL, GRID, INK2, ORANGE, interval, plt

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / 'figures'
m = pd.read_csv(ROOT / 'output/baselines/movement_signal.csv')
m = m[(m.measure == 'normalised') & (m.cohort == 'all') & (m.detached_hand == 'detached_hand_silhouette')]
reps = [('lowlevel', 'Low-level statistics'), ('pixels64', 'Pixels (64 \u00d7 64)'),
        ('dinov2_cls', 'DINOv2 summary token'), ('dinov2_patchmean', 'DINOv2 patch mean'),
        ('openclip', 'OpenCLIP')]
disp = [('delta_FB', 'FB', BLUE, 'o'), ('delta_UL', 'UL', ORANGE, 's'), ('delta_DH', 'DH', AQUA, 'D')]
fig, ax = plt.subplots(figsize=(COL, 2.1))
for i, (rep, label) in enumerate(reps):
    y0 = len(reps) - 1 - i
    for j, (stat, short, color, marker) in enumerate(disp):
        r = m[(m.representation == rep) & (m.statistic == stat)].iloc[0]
        interval(ax, y0 + 0.22 - 0.22 * j, r.estimate, r.ci_low, r.ci_high, color, marker=marker, size=4)
    c = m[(m.representation == rep) & (m.statistic == 'C')].iloc[0]
    print(rep, {s: round(float(m[(m.representation == rep) & (m.statistic == s)].estimate.iloc[0]), 3)
                for s, *_ in disp}, 'C', round(c.estimate, 3), round(c.ci_low, 3), round(c.ci_high, 3))
ax.set_yticks(range(len(reps)), [l for _, l in reps][::-1])
ax.set_xlabel('Movement signal (distance / between-identity spread)')
ax.set_xlim(left=0)
ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.tick_params(axis='y', length=0)
for stat, short, color, marker in disp:
    ax.plot([], [], marker=marker, color=color, ls='', ms=4, label={'FB': 'Full body', 'UL': 'Upper limb', 'DH': 'Detached hand'}[short])
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, handletextpad=0.2, columnspacing=1.2, borderaxespad=0.1)
fig.savefig(OUT / 'fig_gate1.pdf'); fig.savefig(OUT / 'fig_gate1.png', dpi=200)
