"""Figure: held-out evaluation, OpenCLIP spiking networks, readouts as simulated (docs/evaluation/effects.csv)."""
import re
from pathlib import Path

import pandas as pd

from fig_common import BAND, BLUE, GRID, INK2, PAGE, interval, plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'figures'
e = pd.read_csv(ROOT / 'docs/evaluation/effects.csv')
e = e[e.analysis == 'as simulated'].set_index('model')
r = pd.read_csv(ROOT / 'output/human_target/ratios.csv')
r = r[r.scale == 'participant_z'].set_index('ratio')
order = ['H2 (attachment gate)', 'Ungated network', 'Visible-area gate', 'H2-learned', 'H4 (familiarity)',
         'H2 at c+', 'H1 (salience)', 'H0 (hand only)']
labels = ['H2 (continuity gate)', 'Ungated network', 'Visible-area gate', 'H2-learned', 'H4 (familiarity)',
          r'H2 at $c^{+}$', 'H1 (salience)', 'H0 (hand only)']


def parse(cell):
    est, lo, hi = (float(x) for x in re.findall(r'[+-]?\d+\.\d+', cell))
    return est, lo, hi


fig, axes = plt.subplots(1, 3, figsize=(PAGE, 2.05), sharey=True, gridspec_kw=dict(wspace=0.12))
ys = list(range(len(order)))[::-1]
human = {1: ('ratio_DH_to_connected_FDI', r'$\Delta$(DH) / mean($\Delta$FB, $\Delta$UL)  [S1]'),
         2: ('ratio_UL_to_FB_FDI', r'$\Delta$(UL) / $\Delta$(FB)  [S2]')}
for k, ax in enumerate(axes):
    ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis='y', length=0)
    if k > 0:
        key, title = human[k]
        h = r.loc[key]
        ax.axvspan(h.ci_low, h.ci_high, color=BAND, zorder=0, lw=0)
        ax.axvline(h.estimate, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.set_xlabel(title)
    for y, model in zip(ys, order):
        color = BLUE if model.startswith('H2 (') else INK2
        if k == 0:
            interval(ax, y, *parse(e.loc[model, 'C_FDI']), color)
        else:
            val = e.loc[model, 'S1_ratio' if k == 1 else 'S2_ratio']
            ax.plot([val], [y], 'o', color=color, ms=4.5, mec='white', mew=0.8, zorder=3)
axes[0].axvline(0, color=INK2, lw=0.6)
axes[0].set_xlabel(r'$C_{\mathrm{FDI}}$ (within-instance z), 95% CI')
axes[0].set_yticks(ys, labels)
axes[0].set_ylim(-0.6, len(order) - 0.1)
axes[1].set_xlim(-0.75, 1.1); axes[2].set_xlim(0, 1.9)
fig.savefig(OUT / 'fig_heldout.pdf'); fig.savefig(OUT / 'fig_heldout.png', dpi=200)
print(r.loc[['ratio_DH_to_connected_FDI', 'ratio_UL_to_FB_FDI']].round(3))
