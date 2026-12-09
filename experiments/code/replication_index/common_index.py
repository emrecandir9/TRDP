"""Index-finger dataset (Emre's TRDP, 480 families from 20 sources) in the format of replication/common.load_data.

Features are Emre's frozen embeddings (TRDP_index/TRDP/output/features/features.npz), not re-encoded.
Rows = 480 families x 11 conditions x 2 frames. Body code:
    0 full_body, 1 upper_limb, 2 detached_hand_silhouette (primary DH, as in the paper)
    3.. the rectangle DH and the six controls and hand_only (never used to train or to label neurons)
'pose' is the source id (1..20); every fold / participant holds out one source (Emre's grouping rule).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "replication"))
import numpy as np
import pandas as pd

from common import encode, train_layer, evidence, auc, simulate, make_pool  # noqa: F401,E402

# Root of Emre's TRDP repository (this folder sits at <repo>/exploratory/stdp_index/code/replication_index).
# Needs output/features/ and output/handview/ from the data share; override with TRDP_ROOT if they live elsewhere.
TRDP = os.environ.get("TRDP_ROOT", os.path.abspath(os.path.join(HERE, *[".."] * 4)))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
COND_ORDER = ["full_body", "upper_limb", "detached_hand_silhouette", "detached_hand", "hand_stub", "hand_gap_stub",
              "window_arm", "window_hand", "scrambled", "occluded_wrist", "hand_only"]
SHORT = ["FB", "UL", "DH", "DHrect", "stub", "gapstub", "armwin", "handwin", "scram", "occl", "handonly"]
ENC_KEY = {"dinov2": "dinov2_cls", "clip": "openclip", "dinov2_pm": "dinov2_patchmean", "pixels": "pixels64",
           "lowlevel": "lowlevel"}
_CACHE = {}


def load_data(encs=("dinov2", "clip")):
    key = tuple(encs)
    if key in _CACHE:
        return _CACHE[key]
    idx = pd.read_csv(os.path.join(TRDP, "output/features/index.csv"))
    z = np.load(os.path.join(TRDP, "output/features/features.npz"))
    meta = json.load(open(os.path.join(TRDP, "data/source_metadata.json")))
    sex = {v["reference"]: v["apparent_sex"] for v in meta["sources"].values()}
    body = idx.condition.map({c: i for i, c in enumerate(COND_ORDER)}).values.astype(int)
    mov = (idx.frame == "movement").values.astype(int)
    pose = idx.family.str.slice(1, 3).astype(int).values
    fam = np.asarray(idx.family.values, dtype=object)
    emb = {}
    for k in encs:
        X = z[ENC_KEY[k]].astype(np.float64)
        if k == "clip":   # Emre: stored before L2 normalisation
            X = X / np.linalg.norm(X, axis=1, keepdims=True)
        emb[k] = X
    lut = {(f, b, m): i for i, (f, b, m) in enumerate(zip(fam, body, mov))}
    twin = np.array([lut[(f, b, 0)] for f, b in zip(fam, body)])
    diff = {k: np.where((mov == 1)[:, None], X - X[twin], 0.0) for k, X in emb.items()}
    d = dict(emb=emb, diff=diff, body=body, mov=mov, pose=pose, family=fam, twin=twin,
             gender=np.array([1 if sex[p] == "male" else 0 for p in pose]),
             paper=(body <= 2), attached=(body < 2).astype(float), moving=mov.astype(float))
    _CACHE[key] = d
    return d


def split(d, src):
    """train = paper displays of the 19 other sources; test = every row of the held-out source."""
    train = np.where((d["pose"] != src) & d["paper"])[0]
    test = np.where(d["pose"] == src)[0]
    return train, test


def by_cond(score, rows, d):
    """mean score per condition (all 11) and per condition x frame."""
    b, m = d["body"][rows], d["mov"][rows]
    score = score[rows] if len(score) == len(d["body"]) else score
    return ({SHORT[c]: float(score[b == c].mean()) for c in range(len(SHORT))},
            {f"{SHORT[c]}-{'mv' if mm else 'st'}": float(score[(b == c) & (m == mm)].mean())
             for c in range(len(SHORT)) for mm in (0, 1)})
