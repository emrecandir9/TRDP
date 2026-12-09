"""Minimal unsupervised STDP network on GRF-latency spikes (numpy only).

Architecture: n_in input neurons (one spike each at its latency) -> n_exc leaky integrate-and-fire
neurons with hard winner-take-all (the first neuron to cross threshold wins, the rest are inhibited
for the remainder of the image) and an adaptive threshold (homeostasis).
Learning: STDP on the winner only. Inputs that fired at or before the winner's spike are potentiated,
all others depressed (soft-bounded). No labels are used in training.

Usage:
    python stdp_min.py --spikes spikes_grf_128.npz \
        --target TRDP_dataset/latent_representations/snn/condition_rdm_target.npy
    add --no_learn for the random-weight control (same init, no plasticity)
"""
import argparse
import re
import numpy as np
from scipy.stats import spearmanr


def to_steps(T, dt, n_steps):
    s = np.where(np.isnan(T), -1, np.floor(T / dt)).astype(np.int32)
    return np.where(s >= n_steps, -1, s)


def raster(steps_row, n_steps, n_in):
    S = np.zeros((n_steps, n_in), dtype=np.float32)
    idx = np.where(steps_row >= 0)[0]
    S[steps_row[idx], idx] = 1.0
    return S


class Net:
    def __init__(self, n_in, n_exc, n_steps, tau, seed, a_plus, a_minus, theta_plus, theta_decay):
        self.rng = np.random.default_rng(seed)
        self.n_in, self.n_exc, self.n_steps = n_in, n_exc, n_steps
        self.W = self.rng.uniform(0.2, 0.8, size=(n_in, n_exc)).astype(np.float32)
        self.W0 = self.W.copy()
        decay = np.exp(-1.0 / tau)
        t = np.arange(n_steps)
        self.D = np.where(t[:, None] >= t[None, :], decay ** (t[:, None] - t[None, :]), 0.0).astype(np.float32)
        self.theta = np.zeros(n_exc, dtype=np.float32)
        self.thr = 1.0
        self.a_plus, self.a_minus = a_plus, a_minus
        self.theta_plus, self.theta_decay = theta_plus, theta_decay

    def potentials(self, S):
        return (self.D @ S) @ self.W  # (n_steps, n_exc): leaky integration of weighted input spikes

    def calibrate(self, steps, frac, n=200):
        idx = self.rng.choice(len(steps), size=min(n, len(steps)), replace=False)
        peaks = np.array([self.potentials(raster(steps[i], self.n_steps, self.n_in)).max(0) for i in idx])
        self.thr = float(frac * np.median(peaks))
        self.theta_inc = float(self.theta_plus * self.thr)

    def present(self, steps_row, learn):
        S = raster(steps_row, self.n_steps, self.n_in)
        V = self.potentials(S)
        eff = self.thr + self.theta
        above = V > eff[None, :]
        any_t = np.where(above.any(1))[0]
        if len(any_t) == 0:
            return -1, -1
        t_win = int(any_t[0])
        j = int(np.argmax(V[t_win] - eff))
        if learn:
            pre = (steps_row >= 0) & (steps_row <= t_win)
            w = self.W[:, j]
            soft = w * (1.0 - w)
            dw = np.where(pre, self.a_plus, -self.a_minus) * soft
            self.W[:, j] = np.clip(w + dw, 0.0, 1.0)
            self.theta[j] += self.theta_inc
        return j, t_win

    def decay_theta(self):
        self.theta *= self.theta_decay


def parse_pose(fid):
    return np.array([re.search(r'_(p\d+)_s\d+_pr\d+_', str(f)).group(1) for f in fid])


def condition_hist(win, cond, n_exc):
    H = np.zeros((6, n_exc))
    for c in range(6):
        w = win[(cond == c) & (win >= 0)]
        H[c] = np.bincount(w, minlength=n_exc)
    return H


def rdm_rho(H, tgt):
    iu = np.triu_indices(6, 1)
    if np.any(H.sum(1) == 0) or np.any(H.std(1) == 0):
        return float('nan')
    return spearmanr((1 - np.corrcoef(H))[iu], tgt[iu])[0]


def purity(win, labels, n_exc):
    """Wins-weighted share of each neuron's wins that fall in its majority class."""
    tot, maj = 0, 0
    for j in range(n_exc):
        l = labels[win == j]
        if len(l):
            maj += np.bincount(l).max()
            tot += len(l)
    return maj / tot if tot else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spikes", default="spikes_grf_128.npz")
    ap.add_argument("--target", default=None)
    ap.add_argument("--spikes2", default=None, help="second spike file (e.g. encoded frame difference); inputs are concatenated")
    ap.add_argument("--n_exc", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--holdout", default="p06,p07", help="poses held out of training")
    ap.add_argument("--dt", type=float, default=1.0)
    ap.add_argument("--n_steps", type=int, default=30)
    ap.add_argument("--tau", type=float, default=8.0)
    ap.add_argument("--thr_frac", type=float, default=0.9)
    ap.add_argument("--a_plus", type=float, default=0.05)
    ap.add_argument("--a_minus", type=float, default=0.04)
    ap.add_argument("--theta_plus", type=float, default=0.005)
    ap.add_argument("--theta_decay", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_learn", action="store_true")
    ap.add_argument("--out", default="stdp_min_out.npz")
    a = ap.parse_args()

    s = np.load(a.spikes, allow_pickle=True)
    steps = to_steps(s['spike_times'], a.dt, a.n_steps)
    if a.spikes2:
        s2 = np.load(a.spikes2, allow_pickle=True)
        assert len(s2['spike_times']) == len(steps) and (s2['file_id'] == s['file_id']).all(), "row order mismatch"
        steps = np.hstack([steps, to_steps(s2['spike_times'], a.dt, a.n_steps)])
    cond, fid = s['condition_idx'].astype(int), s['file_id']
    pose = parse_pose(fid)
    hold = set(a.holdout.split(',')) if a.holdout else set()
    test_mask = np.isin(pose, list(hold))
    train_idx = np.where(~test_mask)[0]
    test_idx = np.where(test_mask)[0]
    n_in = steps.shape[1]
    print(f"images: {len(steps)} | train {len(train_idx)} | held-out {len(test_idx)} (poses {sorted(hold)}) | inputs {n_in}")

    net = Net(n_in, a.n_exc, a.n_steps, a.tau, a.seed, a.a_plus, a.a_minus, a.theta_plus, a.theta_decay)
    net.calibrate(steps[train_idx], a.thr_frac)
    print(f"calibrated threshold {net.thr:.2f}, theta increment {net.theta_inc:.3f}, learning {'OFF (control)' if a.no_learn else 'ON'}")

    rng = np.random.default_rng(a.seed + 1)
    for ep in range(a.epochs):
        order = rng.permutation(train_idx)
        wins = []
        for i in order:
            j, _ = net.present(steps[i], learn=not a.no_learn)
            wins.append(j)
            net.decay_theta()
        wins = np.array(wins)
        active = wins >= 0
        print(f"epoch {ep + 1}/{a.epochs}: images with a winner {active.mean():.2f}, distinct winners {len(np.unique(wins[active]))}, "
              f"top neuron share {np.bincount(wins[active]).max() / max(active.sum(), 1):.2f}, "
              f"mean |dW| {np.abs(net.W - net.W0).mean():.4f}")

    # Evaluation pass (no learning, theta frozen)
    win = np.full(len(steps), -1, dtype=int)
    for i in range(len(steps)):
        win[i], _ = net.present(steps[i], learn=False)
    body, mov = s['body_continuity'].astype(int), s['movement_type'].astype(int)

    tgt = np.load(a.target) if a.target else None
    print("\n--- evaluation (labels used only here) ---")
    for name, idx in [("train", train_idx), ("held-out", test_idx)]:
        if len(idx) == 0:
            continue
        w = win[idx]
        act = w >= 0
        print(f"[{name}] images with a winner {act.mean():.2f}, distinct winners {len(np.unique(w[act]))}")
        print(f"[{name}] neuron purity: body {purity(w, body[idx], a.n_exc):.2f} (chance ~0.33), "
              f"movement {purity(w, mov[idx], a.n_exc):.2f} (chance ~0.50), 6-way {purity(w, cond[idx], a.n_exc):.2f} (chance ~0.17)")
        if tgt is not None:
            print(f"[{name}] condition-RDM rho vs target: {rdm_rho(condition_hist(win[idx], cond[idx], a.n_exc), tgt):.3f}")

    # Held-out accuracy: label each neuron by its majority class on train images, classify held-out images by winner
    if len(test_idx):
        for lab, y in [("body", body), ("movement", mov), ("6-way", cond)]:
            k = int(y.max()) + 1
            neuron_label = np.full(a.n_exc, -1)
            for j in range(a.n_exc):
                l = y[train_idx][win[train_idx] == j]
                if len(l):
                    neuron_label[j] = np.bincount(l, minlength=k).argmax()
            wt = win[test_idx]
            ok = (wt >= 0) & (neuron_label[np.maximum(wt, 0)] >= 0)
            acc = (neuron_label[wt[ok]] == y[test_idx][ok]).mean() if ok.any() else float('nan')
            print(f"held-out {lab} accuracy from winner identity: {acc:.3f} (on {ok.mean():.2f} of images)")

    np.savez(a.out, W=net.W, W0=net.W0, theta=net.theta, winners=win, thr=net.thr, test_idx=test_idx, train_idx=train_idx)
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
