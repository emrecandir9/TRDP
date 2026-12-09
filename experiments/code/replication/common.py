"""Shared pieces for the replication experiments (Nov 2026).

Everything here reuses the existing pipeline (stdp_min.Net, motor_pool.simulate / neuron_share / features,
encode_grf_latency.grf_latency). The one change is that the PCA of the spike front-end is now fitted on the
TRAINING poses of each fold only (the original pipeline fitted it once on all 1,410 images).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # snn-code/

import numpy as np
from sklearn.decomposition import PCA

from stdp_min import Net, to_steps                      # noqa: E402
from motor_pool import simulate, make_pool, neuron_share, features  # noqa: E402
from encode_grf_latency import grf_latency              # noqa: E402

TRAVAIL = os.path.dirname(os.path.dirname(HERE))
SNN_INPUTS = os.path.join(TRAVAIL, "TRDP_dataset", "latent_representations", "snn", "snn_inputs.npz")
TRIALS = os.path.join(os.path.dirname(HERE), "trials_thumb.npz")
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

ENC_KEY = {"dinov2": "dinov2_cls_raw", "clip": "clip_features_raw"}
# Network constants: unchanged from virtual_participants.py
NET = dict(n_steps=30, tau=8.0, thr_frac=0.9, a_plus=0.05, a_minus=0.04, theta_plus=0.005,
           theta_decay=0.999, epochs=5, dt=1.0)


def load_data():
    """Row-aligned arrays for the 1,410 thumb images (order of trials_thumb.npz)."""
    T = np.load(TRIALS, allow_pickle=True)
    S = np.load(SNN_INPUTS, allow_pickle=True)
    idx = {f: i for i, f in enumerate(S["file_id"])}
    order = np.array([idx[f] for f in T["file_id"]])
    fam = T["family"]
    body, mov = T["body_continuity"].astype(int), T["movement_type"].astype(int)
    pose = np.array([int(g[1:]) for g in T["group"]])
    gender = S["gender"][order].astype(int)            # 1 = male (p01-p04), 0 = female (p05-p07)
    emb = {k: S[v][order].astype(np.float64) for k, v in ENC_KEY.items()}
    # frame-difference input: image minus its static twin (same family and body level), 0 for static images
    diff = {}
    key = {(f, b, m): i for i, (f, b, m) in enumerate(zip(fam, body, mov))}
    twin = np.array([key[(f, b, 0)] for f, b in zip(fam, body)])
    for k, X in emb.items():
        diff[k] = np.where((mov == 1)[:, None], X - X[twin], 0.0)
    return dict(emb=emb, diff=diff, body=body, mov=mov, pose=pose, gender=gender, family=fam,
                file_id=T["file_id"], twin=twin, attached=(body < 2).astype(float), moving=(mov == 1).astype(float))


def encode(X, train_idx, n_pc, whiten, n_rf=10, fit_idx=None):
    """PCA fitted on training rows only -> scaling -> GRF latency spikes (same code as encode_grf_latency.py).
    whiten=True: per-PC z-score (original pipeline). whiten=False: one global scale (keeps PC variances)."""
    fit_idx = train_idx if fit_idx is None else fit_idx
    pca = PCA(n_components=n_pc, random_state=0).fit(X[fit_idx])
    P = pca.transform(X)
    mu, sd = P[fit_idx].mean(0), P[fit_idx].std(0)
    Z = (P - mu) / (sd + 1e-8) if whiten else (P - mu) / (sd[0] + 1e-8)
    return to_steps(grf_latency(Z, n_rf), NET["dt"], NET["n_steps"])


def train_layer(steps, train_idx, n_exc, seed, learn=True):
    net = Net(steps.shape[1], n_exc, NET["n_steps"], NET["tau"], seed, NET["a_plus"], NET["a_minus"],
              NET["theta_plus"], NET["theta_decay"])
    net.calibrate(steps[train_idx], NET["thr_frac"])
    rng = np.random.default_rng(seed + 1)
    for _ in range(NET["epochs"]):
        for i in rng.permutation(train_idx):
            net.present(steps[i], learn=learn)
            net.decay_theta()
    win = np.full(len(steps), -1, dtype=int)
    for i in range(len(steps)):
        win[i], _ = net.present(steps[i], learn=False)
    return win


def evidence(win, flag, train_idx, n_exc):
    """Label winners with their share of TRAINING wins that carry the flag (attached or moving); per-image score."""
    return features(win, neuron_share(win, flag, train_idx, n_exc))


def auc(score, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, score))
