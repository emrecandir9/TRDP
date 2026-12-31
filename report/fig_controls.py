"""Figure: matched control pairs for every model and feature type, as simulated (exploratory, after the evaluation)."""
import re
from pathlib import Path

from fig_common import BLUE, GRID, INK2, ORANGE, PAGE, interval, plt

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / 'figures'
rows = {}
for line in (ROOT / 'docs/evaluation/controls_all_models_exploratory.md').read_text().splitlines():
    cells = [c.strip() for c in line.strip('|').split('|')]
    if len(cells) == 5 and cells[0] in ('openclip', 'dinov2_cls', 'dinov2_patchmean'):
        nums = [float(x) for x in re.findall(r'[+-]?\d+\.\d+', cells[2] + ' ' + cells[3])]
        rows[cells[0], cells[1]] = (nums[:3], nums[3:6])
order = ['H2 (attachment gate)', 'Ungated network', 'Visible-area gate', 'H2-learned', 'H4 (familiarity)',
         'H1 (salience)', 'H0 (hand only)', 'H2 at c+']
labels = ['Connection gate (main model)', 'No gate', 'Visible-area gate', 'Learned connection gate', 'Familiarity gate',
          'Image-change gate', 'Hand-only model', 'Weaker connection gate']
fig, axes = plt.subplots(1, 3, figsize=(PAGE, 2.35), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.08))
ys = list(range(len(order)))[::-1]
for ax, (encoder, title) in zip(axes, [('openclip', 'OpenCLIP'), ('dinov2_cls', 'DINOv2 summary token'),
                                       ('dinov2_patchmean', 'DINOv2 patch mean')]):
    ax.axvline(0, color=INK2, lw=0.6)
    for y, m in zip(ys, order):
        interval(ax, y + 0.16, *rows[encoder, m][0], BLUE, size=3.4)
        interval(ax, y - 0.16, *rows[encoder, m][1], ORANGE, marker='s', size=3.4)
    ax.set_title(title, pad=3)
    ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis='y', length=0)
axes[0].set_yticks(ys, labels)
axes[1].set_xlabel('Connected minus disconnected image: difference in movement effect (z units)')
for marker, color, label in (('o', BLUE, 'Hand stub $-$ gap stub'), ('s', ORANGE, 'Arm window $-$ hand window')):
    axes[1].plot([], [], marker=marker, color=color, ls='', ms=4, label=label)
fig.legend(*axes[1].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.5, 0.97), ncol=2, frameon=False,
           handletextpad=0.2, columnspacing=1.5)
fig.savefig(OUT / 'fig_controls.pdf'); fig.savefig(OUT / 'fig_controls.png', dpi=200)
print(len(rows))
