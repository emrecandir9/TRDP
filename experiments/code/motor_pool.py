"""Motor pool with a hand-wired gate on top of two unsupervised STDP layers.

Layer 1 (image layer) and layer 2 (movement-change layer) are two runs of stdp_min.py: one on the
image spikes, one on the encoded frame-difference spikes. Each image makes one winner in each layer.

Step 1  Label the winners (TRAIN poses only): for every layer-1 neuron, the share of its wins that
        are attached-hand images (full body or upper limb); for every layer-2 neuron, the share that
        are movement images. This uses the stimulus design factors, never the MEP amplitudes.
Step 2  Per image: a = attachment evidence, m = movement evidence, both in [0, 1].
Step 3  Hand-wired gate: drive = a * (1 + m). Movement adds drive only if the hand is attached,
        and attachment and movement are weighted equally (no free parameter).
Step 4  Motor pool: N leaky integrate-and-fire neurons with fixed, low, evenly spread thresholds receive that
        drive as a constant current; the pooled firing rate (closed-form LIF response) is the response
        amplitude (the MEP proxy). With these thresholds the pool is close to a linear amplifier.
        Nothing here is fitted to the target or to any data.
Step 5  Per-condition mean rate -> model RDM |rate_i - rate_j| -> Spearman rho vs the target.

Usage:
  python motor_pool.py --spikes spikes_grf_128.npz --img run_img.npz --diff run_diff.npz \
      --target TRDP_dataset/latent_representations/snn/condition_rdm_target.npy \
      [--img_ctrl run_img_ctrl.npz --diff_ctrl run_diff_ctrl.npz] [--brief]
"""
import argparse
import numpy as np
from scipy.stats import spearmanr

IU = np.triu_indices(6, 1)
NAMES = ["FB-st", "FB-dy", "UL-st", "UL-dy", "DH-st", "DH-dy"]


def simulate(I, th, tau=20.0):
    """Pooled firing rate (spikes per ms) of leaky integrate-and-fire neurons with thresholds th driven by a
    constant current I: closed-form LIF response, rate_j = 1 / (tau * ln(I / (I - th_j))) if I > th_j else 0."""
    I = np.asarray(I, float)[:, None]
    th = np.asarray(th, float)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(I > th, 1.0 / (tau * np.log(I / (I - th))), 0.0)
    return r.mean(1)


def make_pool(n=12):
    """Fixed, low, evenly spread thresholds: the pooled rate is then close to linear in the drive
    (rate at drive 1 is about half the rate at drive 2). Nothing here looks at the target or at any data."""
    th = np.linspace(0.02, 0.2, n)
    return th, simulate(np.array([0.0, 1.0, 2.0]), th)


def neuron_share(win, flag, train_idx, n_exc):
    """Share of each neuron's TRAIN wins with flag==1; neurons never seen get the global share."""
    w, f = win[train_idx], flag[train_idx]
    ok = w >= 0
    glob = f[ok].mean()
    share = np.full(n_exc, glob)
    for j in range(n_exc):
        sel = w == j
        if sel.any():
            share[j] = f[sel].mean()
    return share


def features(win, share):
    out = np.full(len(win), share.mean())
    ok = win >= 0
    out[ok] = share[win[ok]]
    return out


def score(rate, cond, idx, T):
    mean = np.array([rate[idx][cond[idx] == c].mean() for c in range(6)])
    M = np.abs(mean[:, None] - mean[None, :])
    return spearmanr(M[IU], T[IU])[0], mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spikes", required=True, help="spike npz with the labels (any of the two encodings)")
    ap.add_argument("--img", required=True, help="stdp_min.py output for the image layer")
    ap.add_argument("--diff", required=True, help="stdp_min.py output for the frame-difference layer")
    ap.add_argument("--img_ctrl", default=None)
    ap.add_argument("--diff_ctrl", default=None)
    ap.add_argument("--target", required=True)
    ap.add_argument("--n_pool", type=int, default=12)
    ap.add_argument("--brief", action="store_true")
    a = ap.parse_args()

    s = np.load(a.spikes, allow_pickle=True)
    cond = s["condition_idx"].astype(int)
    body, mov = s["body_continuity"].astype(int), s["movement_type"].astype(int)
    attached = (body < 2).astype(float)
    moving = (mov == 1).astype(float)
    T = np.load(a.target)
    th, pool_rates = make_pool(a.n_pool)

    def load(img_path, diff_path):
        ri, rd = np.load(img_path, allow_pickle=True), np.load(diff_path, allow_pickle=True)
        assert (ri["train_idx"] == rd["train_idx"]).all(), "layers used different splits"
        return ri["winners"], rd["winners"], ri["W"].shape[1], rd["W"].shape[1], ri["train_idx"], ri["test_idx"]

    wi, wd, ni, nd, tr, te = load(a.img, a.diff)
    ai = features(wi, neuron_share(wi, attached, tr, ni))
    mi = features(wd, neuron_share(wd, moving, tr, nd))

    def drive(a_, m_, mode):
        return {"gated": a_ * (1 + m_), "additive": a_ + m_, "attach": 2 * a_, "move": 2 * m_}[mode]

    rows = []
    for name, a_, m_, mode in [
        ("learned, gated  [model]", ai, mi, "gated"),
        ("learned, additive (no gate)", ai, mi, "additive"),
        ("learned, attachment only", ai, mi, "attach"),
        ("learned, movement only", ai, mi, "move"),
    ]:
        rows.append((name, a_, m_, mode))
    if a.img_ctrl and a.diff_ctrl:
        ci, cd, cni, cnd, ctr, _ = load(a.img_ctrl, a.diff_ctrl)
        rows.append(("control (random weights), gated",
                     features(ci, neuron_share(ci, attached, ctr, cni)),
                     features(cd, neuron_share(cd, moving, ctr, cnd)), "gated"))
    rows.append(("oracle features, gated (circuit bound)", attached, moving, "gated"))

    res = {}
    for name, a_, m_, mode in rows:
        rate = simulate(np.clip(drive(a_, m_, mode), 0, 2).astype(float), th)
        r_te, mean = score(rate, cond, te, T)
        r_all, _ = score(rate, cond, np.arange(len(cond)), T)
        res[name] = (r_te, r_all, mean)

    if a.brief:
        keys = [("learned", "learned, gated  [model]"), ("additive", "learned, additive (no gate)"),
                ("attach", "learned, attachment only"), ("move", "learned, movement only"),
                ("control", "control (random weights), gated"), ("oracle", "oracle features, gated (circuit bound)")]
        print(" ".join(f"{k}={res[v][0]:6.3f}" for k, v in keys if v in res))
        return

    print(f"pool: {a.n_pool} LIF neurons; rate at drive 0 / 1 / 2 = {pool_rates[0]:.4f} / {pool_rates[1]:.4f} / {pool_rates[2]:.4f} "
          f"(linear amplifier: ratio {pool_rates[1] / pool_rates[2]:.2f})")
    for nm, f, y in [("attachment detector (layer 1)", ai, attached), ("movement detector (layer 2)", mi, moving)]:
        print(f"{nm}: held-out accuracy {((f[te] > 0.5) == (y[te] > 0.5)).mean():.3f}")
    print(f"\n{'held-out poses':<40}{'rho':>7}{'rho(all)':>10}   mean rate / rate of attached-dynamic: " + " ".join(f"{n:>6}" for n in NAMES))
    for name, (r_te, r_all, mean) in res.items():
        ref = (mean[1] + mean[3]) / 2
        print(f"{name:<40}{r_te:7.3f}{r_all:10.3f}   " + " " * 38 + " ".join(f"{m / ref:6.2f}" if ref > 0 else "   nan" for m in mean))
    print("\ntarget amplitudes for comparison: 0.50  1.00  0.50  1.00  0.00  0.00")


if __name__ == "__main__":
    main()
