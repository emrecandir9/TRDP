"""Foveated inputs (fovea/DESIGN.md): Emre's hand-centred views aligned to the rows of common_index.load_data.
hand_only has no hand-centred view: its rows get NaN and are excluded (valid mask)."""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import common_index as ci                                  # noqa: E402
from common import NET, grf_latency, to_steps              # noqa: E402  (replication/common.py)

HANDVIEW = os.path.join(ci.TRDP, "output/handview")
HV_SHA = "324d98ecf8fec46b4f2aa6edf33c5a42d0d8f7dbff65ad5e9077a75bf8669db1"
HV_KEY = {"dinov2": "dinov2_cls", "clip": "openclip", "lowlevel": "lowlevel"}
VARIANTS = {   # name: list of (source, encoder, scale) blocks
    "FP2": [("fovea", "dinov2", 2.0), ("scene", "dinov2", None)],
    "F1.5": [("fovea", "dinov2", 1.5)], "F2": [("fovea", "dinov2", 2.0)], "F3": [("fovea", "dinov2", 3.0)],
    "FP1.5": [("fovea", "dinov2", 1.5), ("scene", "dinov2", None)],
    "FP3": [("fovea", "dinov2", 3.0), ("scene", "dinov2", None)],
    "FP2_clip": [("fovea", "clip", 2.0), ("scene", "clip", None)],
    "FP2_low": [("fovea", "lowlevel", 2.0), ("scene", "lowlevel", None)],
}


def load_fovea(d):
    """dict (encoder, scale) -> array aligned to d's rows (NaN rows for hand_only)."""
    import hashlib
    assert hashlib.sha256(open(os.path.join(HANDVIEW, "features.npz"), "rb").read()).hexdigest() == HV_SHA
    idx = pd.read_csv(os.path.join(HANDVIEW, "index.csv"))
    z = np.load(os.path.join(HANDVIEW, "features.npz"))
    cond = np.array([ci.COND_ORDER[b] for b in d["body"]])
    frame = np.where(d["mov"] == 1, "movement", "static")
    out = {}
    for enc, key in HV_KEY.items():
        X = z[key].astype(np.float64)
        if enc == "clip":
            X = X / np.linalg.norm(X, axis=1, keepdims=True)
        for s in (1.5, 2.0, 3.0):
            sub = idx[idx.scale == s]
            lut = {(f, c, fr): i for i, f, c, fr in zip(sub.index, sub.family, sub.condition, sub.frame)}
            rows = np.array([lut.get((f, c, fr), -1) for f, c, fr in zip(d["family"], cond, frame)])
            A = np.full((len(rows), X.shape[1]), np.nan)
            A[rows >= 0] = X[rows[rows >= 0]]
            out[(enc, s)] = A
    return out


def load_all():
    d = ci.load_data(("dinov2", "clip", "lowlevel"))
    d["fovea"] = load_fovea(d)
    d["valid"] = d["body"] != ci.COND_ORDER.index("hand_only")
    return d


def block(d, src, enc, s):
    return d["fovea"][(enc, s)] if src == "fovea" else d["emb"][enc]


def encode_blocks(d, variant, train, n_pc=8, n_rf=10):
    """Each block: PCA (min(n_pc, dim)) and per-PC whitening fitted on training rows; blocks concatenated, then
    the GRF latency code of common.encode. Rows outside `valid` get the training mean (Z = 0)."""
    from sklearn.decomposition import PCA
    Zs = []
    v = d["valid"]
    for src, enc, s in VARIANTS[variant]:
        X = block(d, src, enc, s)
        k = min(n_pc, X.shape[1])
        pca = PCA(n_components=k, random_state=0).fit(X[train])
        P = np.zeros((len(X), k))
        P[v] = pca.transform(X[v])
        mu, sd = P[train].mean(0), P[train].std(0) + 1e-8
        Z = (P - mu) / sd
        Z[~v] = 0.0
        Zs.append(Z)
    Z = np.concatenate(Zs, 1)
    return to_steps(grf_latency(Z, n_rf), NET["dt"], NET["n_steps"])
