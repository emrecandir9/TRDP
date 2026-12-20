"""Figure: unsupervised STDP comparison model (exploratory). (a) attachment evidence per display;
(b) false-positive rate of two tests on comparisons whose simulated effect is zero."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fig_common import BLUE, GRID, INK2, ORANGE, PAGE, plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'figures'
RUN = ROOT / 'experiments/code/replication_index/out'
idx = pd.read_csv(ROOT / 'output/features/index.csv')
cond = np.asarray(idx.condition.values, dtype=object)
disp = [('full_body', 'FB'), ('upper_limb', 'UL'), ('detached_hand_silhouette', 'DH'), ('hand_stub', 'Stub'),
        ('hand_gap_stub', 'Gap stub'), ('window_arm', 'Arm win.'), ('window_hand', 'Hand win.')]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(PAGE, 2.05), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.55))
x = np.arange(len(disp))
for off, (variant, label, color, marker) in zip((-0.14, 0.14), [('v1', 'STDP layer (v1)', BLUE, 'o'),
                                                                 ('rule', 'Continuity rule', INK2, 's')]):
    z = np.load(RUN / f'participants_{variant}.npz')
    vals = []
    for c, _ in disp:
        per = [z['a'][p][cond[z['test'][p]] == c].mean() for p in range(len(z['test']))]
        vals.append(per)
    vals = np.array(vals)
    a1.scatter(np.repeat(x + off, vals.shape[1]) + np.random.default_rng(0).uniform(-0.04, 0.04, vals.size),
               vals.ravel(), s=3, color=color, alpha=0.25, lw=0)
    a1.plot(x + off, vals.mean(1), marker=marker, ls='', color=color, ms=4.5, mec='white', mew=0.8, label=label)
    print(variant, dict(zip([d for _, d in disp], vals.mean(1).round(2))))
a1.set_xticks(x, [d for _, d in disp], rotation=30, ha='right', rotation_mode='anchor')
a1.set_ylabel(r'Attachment evidence $e_{\mathrm{a}}$ or continuity $a$')
a1.set_ylim(-0.05, 1.05)
a1.yaxis.grid(True, color=GRID, lw=0.5); a1.set_axisbelow(True)
a1.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handletextpad=0.2, columnspacing=1.0)

e = json.load(open(RUN / 'e4_human_noise.json'))
nulls = [k for k, v in e['kind'].items() if v == 'null']
nulls.sort(key=lambda k: e['sim_sig_rate']['pooled'][k])
y = np.arange(len(nulls))
a2.axvline(0.05, color=INK2, lw=0.8, ls=(0, (3, 2)))
for test, label, color, marker in [('pooled', 'Trial-level mixed model', ORANGE, 'D'),
                                   ('paired', 'Paired t test on participant means', BLUE, 'o')]:
    a2.plot([e['sim_sig_rate'][test][k] for k in nulls], y, marker=marker, ls='', color=color, ms=4,
            mec='white', mew=0.7, label=label)
a2.set_yticks(y, [k.replace(' - ', ' $-$ ').replace('movement effect, ', 'movement, ') for k in nulls])
a2.set_xlabel('Share of simulated sessions with p < .05')
a2.set_xlim(0, 0.72)
a2.xaxis.grid(True, color=GRID, lw=0.5); a2.set_axisbelow(True); a2.tick_params(axis='y', length=0, labelsize=6.5)
a2.legend(loc='lower center', bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False, handletextpad=0.2, columnspacing=1.0)
fig.savefig(OUT / 'fig_stdp.pdf'); fig.savefig(OUT / 'fig_stdp.png', dpi=200)
print('sessions', e['reps'], {k: (e['sim_sig_rate']['pooled'][k], e['sim_sig_rate']['paired'][k]) for k in nulls})
