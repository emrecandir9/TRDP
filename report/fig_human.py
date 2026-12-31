"""Figure: human movement effects per display and muscle (participant level, participant_z)."""
from pathlib import Path

import numpy as np
import pandas as pd

from fig_common import BLUE, COL, GREY, GRID, INK2, plt

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / 'figures'
cells = pd.read_csv(ROOT / 'output/human_target/participant_cells.csv')
cells = cells[cells.scale == 'participant_z']
con = pd.read_csv(ROOT / 'output/human_target/contrasts.csv')
con = con[con.scale == 'participant_z'].set_index('contrast')
assert len(cells) == 32

disp = [('full_body', 'FB'), ('upper_limb', 'UL'), ('detached_hand', 'DH')]
rng = np.random.default_rng(1)
fig, axes = plt.subplots(1, 2, figsize=(COL, 2.05), sharey=True, gridspec_kw=dict(wspace=0.08))
for ax, muscle in zip(axes, ('FDI', 'ADM')):
    ax.axhline(0, color=INK2, lw=0.6, zorder=1)
    for x, (d, short) in enumerate(disp):
        delta = cells[f'{d}|movement|{muscle}'] - cells[f'{d}|static|{muscle}']
        ax.scatter(x - 0.18 + rng.uniform(-0.07, 0.07, len(delta)), delta, s=5, color=GREY,
                   alpha=0.55, lw=0, zorder=2)
        row = con.loc[f'delta_{short}_{muscle}']
        assert abs(row.estimate - delta.mean()) < 1e-9
        color = BLUE if muscle == 'FDI' else INK2
        ax.plot([x + 0.12] * 2, [row.ci_low, row.ci_high], color=color, lw=1.2, zorder=3)
        ax.plot([x + 0.12] * 2, [row.ci_low, row.ci_high], '_', color=color, ms=3.5, mew=0.8, zorder=3)
        ax.plot([x + 0.12], [row.estimate], 'o', color=color, ms=3.4, mew=0, zorder=4)
    ax.set_xticks(range(3), [s for _, s in disp])
    ax.set_xlim(-0.55, 2.45)
    ax.set_title({'FDI': 'Index finger (FDI, target)', 'ADM': 'Little finger (ADM, control)'}[muscle], pad=3, fontsize=7.5)
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
axes[0].set_ylabel(r'Movement effect $\Delta$ (participant SD)')
fig.savefig(OUT / 'fig_human.pdf'); fig.savefig(OUT / 'fig_human.png', dpi=200)
print(con.loc[['delta_FB_FDI', 'delta_UL_FDI', 'delta_DH_FDI', 'delta_FB_ADM', 'delta_UL_ADM', 'delta_DH_ADM'],
              ['estimate', 'ci_low', 'ci_high', 't', 'p', 'n_positive']].round(3))
