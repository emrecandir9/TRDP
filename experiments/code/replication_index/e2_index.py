"""E2 (stage A) on the index dataset: 32 gender-matched virtual participants, each with its own STDP layers trained
on the paper displays (FB, UL, DH silhouette) of the 19 sources other than its held-out source.
Paper: 21 female, 11 male; the dataset has 10 female and 10 male sources (data/source_metadata.json), so female
participants cycle over the 10 female sources (2-3 each) and male participants over the 10 male ones (1-2 each).
a, m (and f) are stored for EVERY row of the held-out source, controls included.

Variants: v0 (DINOv2 128 PCs whitened, thumb v2 front-end), v1 (front-end chosen by E1 on this dataset, --v1),
v1_rand (plasticity off), v1_shuf (shuffled training labels), oracle (a = attached label),
rule (a = Emre's forearm continuity, data/context_continuity.json; m from v1's learned difference layer).
    python3 replication_index/e2_index.py --v1 dinov2,8,1
"""
import argparse, json, multiprocessing as mp, os
import numpy as np
from common_index import load_data, split, encode, train_layer, evidence, OUT, TRDP, COND_ORDER

D = {}
N_EXC = 300
DIFF = ("dinov2", 32, True)
FEMALE = [5, 6, 7, 8, 9, 11, 14, 15, 17, 20]
MALE = [1, 2, 3, 4, 10, 12, 13, 16, 18, 19]


def assignment():
    f = [FEMALE[i % 10] for i in range(21)]
    m = [MALE[i % 10] for i in range(11)]
    return [(k, s, 0) for k, s in enumerate(f)] + [(21 + k, s, 1) for k, s in enumerate(m)]


def rule_a(d):
    cc = json.load(open(os.path.join(TRDP, "data/context_continuity.json")))["sources"]
    a = np.zeros(len(d["body"]))
    for i, (s, b) in enumerate(zip(d["pose"], d["body"])):
        c = COND_ORDER[b]
        a[i] = cc[str(s)].get(c, 0.0)  # hand_only has no forearm -> 0
    return a


def one(job):
    variant, (k, src, gender) = job
    d, img = D["d"], D["img"]
    train, test = split(d, src)
    att, movf, fb = d["attached"].copy(), d["moving"].copy(), (d["body"] == 0).astype(float)
    if variant == "oracle":
        return dict(variant=variant, participant=k, pose=src, gender=gender, test=test, a=att[test], m=movf[test], f=fb[test])
    learn = variant != "v1_rand"
    enc, n_pc, wh = img["v0"] if variant == "v0" else img["v1"]
    tr_mov = train[d["mov"][train] == 1]
    s2 = encode(d["diff"][DIFF[0]], train, DIFF[1], DIFF[2], fit_idx=tr_mov)
    w2 = train_layer(s2, train, N_EXC, seed=1000 + k, learn=learn)
    if variant == "v1_shuf":
        rng = np.random.default_rng(5000 + k)
        for v in (att, movf, fb):
            v[train] = rng.permutation(v[train])
    m = evidence(w2, movf, train, N_EXC)
    if variant == "rule":
        a = D["rule"]; f = fb
    else:
        s1 = encode(d["emb"][enc], train, n_pc, wh)
        w1 = train_layer(s1, train, N_EXC, seed=k, learn=learn)
        a = evidence(w1, att, train, N_EXC); f = evidence(w1, fb, train, N_EXC)
    return dict(variant=variant, participant=k, pose=src, gender=gender, test=test, a=a[test], m=m[test], f=f[test])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=22)
    ap.add_argument("--v1", default="dinov2,8,1")
    ap.add_argument("--variants", default="v0,v1,v1_rand,v1_shuf,oracle,rule")
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    e, n, w = a.v1.split(",")
    D["img"] = {"v0": ("dinov2", 128, True), "v1": (e, int(n), bool(int(w)))}
    D["d"] = d = load_data(("dinov2", "clip", "lowlevel"))
    D["rule"] = rule_a(d)
    jobs = [(v, p) for v in a.variants.split(",") for p in assignment()]
    with mp.get_context("fork").Pool(a.jobs) as pool:
        res = pool.map(one, jobs)
    for v in a.variants.split(","):
        R = [r for r in res if r["variant"] == v]
        out = dict(participant=np.array([r["participant"] for r in R]), pose=np.array([r["pose"] for r in R]),
                   gender=np.array([r["gender"] for r in R]))
        for key in ["test", "a", "m", "f"]:
            out[key] = np.array([r[key] for r in R], dtype=object)
        np.savez(os.path.join(OUT, f"participants_{v}{a.suffix}.npz"), **out)
        A = np.concatenate([r["a"] for r in R]); M = np.concatenate([r["m"] for r in R]); T = np.concatenate([r["test"] for r in R])
        print(f"{v:<8} a by display: " + " ".join(f"{c[:6]}={A[d['body'][T] == i].mean():.2f}" for i, c in enumerate(COND_ORDER))
              + " | m mv/st DH,FB: " + " ".join(f"{M[(d['body'][T] == b) & (d['mov'][T] == mm)].mean():.2f}" for b in (0, 2) for mm in (1, 0)), flush=True)


if __name__ == "__main__":
    main()
