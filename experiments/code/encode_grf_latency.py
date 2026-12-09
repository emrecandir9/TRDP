"""DINOv2 CLS embeddings -> PCA -> global (or per-PC) scaling -> GRF latency spikes.

Usage:
    python encode_grf_latency.py --emb ../TRDP_dataset/latent_representations/snn/snn_inputs.npz --key dinov2_cls_raw --out spikes_grf.npz
    [--n_pc 32] [--whiten] [--n_rf 10] [--t_max 20.0] [--min_act 0.1] [--clip 3.0]

--emb: .npy (N, D) or .npz; for .npz pass --key. Label arrays in the same .npz are copied to the
output unchanged so row order stays aligned.
Output npz: spike_times (N, n_pc*n_rf) in ms, NaN = no spike; pcs; z; labels; params.
"""
import argparse
import numpy as np
from sklearn.decomposition import PCA
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist

LABEL_KEYS = ["body_continuity", "movement_type", "condition_idx", "pose_idx",
              "seed", "gender", "sample_id", "file_id", "family", "group"]


def grf_latency(z, n_rf=10, t_max=20.0, min_act=0.1, clip=3.0):
    """z: (N, D) scaled. Returns (N, D*n_rf) spike times in ms; NaN where activation < min_act.
    Centers span [-clip, clip], so signed values need no ON/OFF split. Stronger activation -> earlier spike."""
    z = np.clip(z, -clip, clip)
    centers = np.linspace(-clip, clip, n_rf)
    sigma = centers[1] - centers[0]
    act = np.exp(-((z[:, :, None] - centers[None, None, :]) ** 2) / (2 * sigma ** 2))
    t = (1.0 - act) * t_max
    t[act < min_act] = np.nan
    return t.reshape(len(z), -1)


def spike_time_features(t, t_max):
    """Dense surrogate for RDM checks: earlier spike -> larger value, silent -> 0."""
    return np.where(np.isnan(t), 0.0, 1.0 - t / t_max)


def load_inputs(path, key):
    if not path.endswith(".npz"):
        return np.load(path).astype(np.float64), {}
    z = np.load(path, allow_pickle=True)
    if key is None or key not in z.files:
        raise SystemExit(f"--key required; available keys: {z.files}")
    X = z[key].astype(np.float64)
    labels = {k: z[k] for k in LABEL_KEYS if k in z.files and len(z[k]) == len(X)}
    return X, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--key", default=None, help="array name inside an .npz input")
    ap.add_argument("--out", default="spikes_grf.npz")
    ap.add_argument("--n_pc", type=int, default=32)
    ap.add_argument("--n_rf", type=int, default=10)
    ap.add_argument("--t_max", type=float, default=20.0)
    ap.add_argument("--min_act", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=3.0)
    ap.add_argument("--n_check", type=int, default=400)
    ap.add_argument("--whiten", action="store_true", help="per-PC z-score instead of global scaling")
    a = ap.parse_args()

    X, labels = load_inputs(a.emb, a.key)
    print(f"embeddings: {X.shape}, range [{X.min():.3f}, {X.max():.3f}], labels kept: {list(labels)}")

    pca = PCA(n_components=a.n_pc, random_state=0).fit(X)
    P = pca.transform(X)
    print(f"PCA-{a.n_pc} explained variance: {pca.explained_variance_ratio_.sum():.3f}")

    if a.whiten:  # per-PC z-score equalises all PCs -> distorts relative geometry
        Z = (P - P.mean(0)) / (P.std(0) + 1e-8)
    else:         # single global scale: uses the full range but keeps relative PC variances
        Z = (P - P.mean(0)) / (P[:, 0].std() + 1e-8)

    T = grf_latency(Z, a.n_rf, a.t_max, a.min_act, a.clip)
    print(f"spike_times: {T.shape}, silent fraction: {np.isnan(T).mean():.3f}, "
          f"mean spikes/sample: {(~np.isnan(T)).sum(1).mean():.1f}")

    # Geometry preservation: original embedding distances vs PCA / spike-time distances
    rng = np.random.default_rng(0)
    idx = rng.choice(len(X), size=min(a.n_check, len(X)), replace=False)
    d_orig = pdist(X[idx], "cosine")
    d_pca = pdist(P[idx], "euclidean")
    d_spk = pdist(spike_time_features(T[idx], a.t_max), "euclidean")
    print(f"Spearman(orig cosine, PCA euclid):   {spearmanr(d_orig, d_pca)[0]:.3f}")
    print(f"Spearman(orig cosine, spike-time):   {spearmanr(d_orig, d_spk)[0]:.3f}  <- encoding floor")

    np.savez(a.out, spike_times=T, pcs=P, z=Z, n_pc=a.n_pc, n_rf=a.n_rf,
             t_max=a.t_max, min_act=a.min_act, clip=a.clip, **labels)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
