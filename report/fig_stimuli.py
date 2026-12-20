"""Figure 1 of the final report: one family's paper displays and the controls (rendered, not stored)."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import silhouette as s  # noqa: E402
import controls  # noqa: E402

FAMILY = 'r12_birch_s9_neutral'
OUT = Path(__file__).resolve().parent / 'figures'
fam = ROOT / 'data' / 'accepted' / FAMILY
sil = ROOT / 'data' / 'accepted_silhouette' / FAMILY / 'detached_hand_silhouette'
source = next(x for x in s.read(s.DATA / 'frozen_sources.json')['sources'] if x['reference'] == 12)


def img(path):
    return np.array(Image.open(path).convert('RGB'))


full = {f: img(fam / 'full_body' / f'{f}.png') for f in s.FRAMES}
tiles = {
    'fb_static': full['static'], 'fb_movement': full['movement'],
    'ul_movement': img(fam / 'upper_limb' / 'movement.png'),
    'dh_movement': img(sil / 'movement.png'),
    'dhrect_movement': img(fam / 'detached_hand' / 'movement.png'),
}
for name in ('hand_stub', 'hand_gap_stub', 'window_arm', 'window_hand', 'scrambled'):
    tiles[name] = controls.render(full['movement'], source, name, 'movement')

for k, v in tiles.items():
    Image.fromarray(v).save(OUT / f'stim_{k}_full.png')
print(source['used_hand_box'], source['upper_limb_cutoff'], {k: v.shape for k, v in tiles.items()})

# ---- montage
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_common import PAGE, plt  # noqa: E402

hand = (330, 110, 940, 720)
ctx = (230, 60, 1290, 1120)


def crop(a, box):
    x0, y0, x1, y1 = box
    return a[y0:y1, x0:x1]


row1 = [(tiles['fb_static'], 'FB, static'), (tiles['fb_movement'], 'FB, movement'),
        (tiles['ul_movement'], 'UL, movement'), (tiles['dh_movement'], 'DH, movement'),
        (crop(full['static'], hand), 'Static, crop'), (crop(full['movement'], hand), 'Movement, crop')]
row2 = [(crop(tiles['dhrect_movement'], ctx), 'DH rectangle'), (crop(tiles['hand_stub'], ctx), 'Hand stub'),
        (crop(tiles['hand_gap_stub'], ctx), 'Gap stub'), (crop(tiles['window_arm'], ctx), 'Arm window'),
        (crop(tiles['window_hand'], ctx), 'Hand window'), (crop(tiles['scrambled'], ctx), 'Scrambled')]
fig, axes = plt.subplots(2, 6, figsize=(PAGE, 2.75), gridspec_kw=dict(wspace=0.05, hspace=0.22))
letters = 'abcdefghijkl'
for i, (ax, (a, label)) in enumerate(zip(axes.ravel(), row1 + row2)):
    ax.imshow(Image.fromarray(a).resize((500, 500), Image.LANCZOS))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color('#bdbdbd'); sp.set_linewidth(0.5)
    ax.set_xlabel(f'({letters[i]}) {label}', fontsize=7, labelpad=2)
fig.savefig(OUT / 'fig_stimuli.pdf')
fig.savefig(OUT / 'fig_stimuli.png', dpi=150)
for k in tiles:
    (OUT / f'stim_{k}_full.png').unlink()
