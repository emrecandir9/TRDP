"""Figure: matched control pairs for every model, OpenCLIP, as simulated (exploratory, after the evaluation)."""
import re
from pathlib import Path

from fig_common import BLUE, COL, GRID, INK2, interval, plt

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / 'figures'
rows = {}
for line in (ROOT / 'docs/evaluation/controls_all_models_exploratory.md').read_text().splitlines():
    cells = [c.strip() for c in line.strip('|').split('|')]
    if len(cells) == 5 and cells[0] == 'openclip':
        nums = [float(x) for x in re.findall(r'[+-]?\d+\.\d+', cells[2] + ' ' + cells[3])]
        rows[cells[1]] = (nums[:3], nums[3:6])
order = ['H2 (attachment gate)', 'Ungated network', 'Visible-area gate', 'H2-learned', 'H4 (familiarity)',
         'H2 at c+', 'H1 (salience)', 'H0 (hand only)']
labels = ['H2 (continuity gate)', 'Ungated network', 'Visible-area gate', 'H2-learned', 'H4 (familiarity)',
          r'H2 at $c^{+}$', 'H1 (salience)', 'H0 (hand only)']
fig, axes = plt.subplots(1, 2, figsize=(COL, 2.1), sharey=True, gridspec_kw=dict(wspace=0.1))
ys = list(range(len(order)))[::-1]
for k, (ax, title) in enumerate(zip(axes, ['Stub $-$ gap stub', 'Arm window $-$ hand window'])):
    ax.axvline(0, color=INK2, lw=0.6)
    for y, m in zip(ys, order):
        interval(ax, y, *rows[m][k], BLUE if m.startswith('H2 (') else INK2, size=4)
    ax.set_xlabel(title)
    ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis='y', length=0)
axes[0].set_yticks(ys, labels)
fig.savefig(OUT / 'fig_controls.pdf'); fig.savefig(OUT / 'fig_controls.png', dpi=200)
print({m: rows[m] for m in order})
