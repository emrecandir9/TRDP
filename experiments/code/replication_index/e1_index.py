"""E1 on the index dataset: spike front-end sweep, 20 leave-one-source-out folds x 2 seeds.
Same selection rule as the thumb E1 (highest TRAINING-source AUC). Adds what the thumb data could not test:
the attachment evidence a on Emre's matched controls (stub vs gap stub, arm vs hand window), scrambled,
occluded wrist, rectangle DH and hand-only, none of which is ever used for training or neuron labels.
    python3 replication_index/e1_index.py --jobs 22
"""
import argparse, itertools, json, multiprocessing as mp, os
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from common_index import load_data, split, encode, train_layer, evidence, auc, by_cond, OUT

D = {}


def run(job):
    layer, enc, n_pc, whiten, n_exc, src, seed = job
    d = D["d"]
    train, test = split(d, src)
    pm = d["paper"][test]
    if layer == "img":
        X, flag = d["emb"][enc], d["attached"]
        fit = train
    elif layer == "diff":
        X, flag = d["diff"][enc], d["moving"]
        fit = train[d["mov"][train] == 1]
    if layer == "probe":   # linear probe on the same PCs (no spikes): what is linearly available
        X, flag = d["emb"][enc], d["attached"]
        P = PCA(n_components=n_pc, random_state=0).fit(X[train])
        Z = P.transform(X); mu, sd = Z[train].mean(0), Z[train].std(0) + 1e-8
        Z = (Z - mu) / sd
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(Z[train], flag[train])
        s = clf.predict_proba(Z)[:, 1]
    else:
        steps = encode(X, train, min(n_pc, X.shape[1]), whiten, fit_idx=fit)
        win = train_layer(steps, train, n_exc, seed=1000 * seed + src)
        s = evidence(win, flag, train, n_exc)
    cm, cfm = by_cond(s, test, d)
    r = dict(layer=layer, enc=enc, n_pc=n_pc, whiten=whiten, n_exc=n_exc, src=int(src), seed=seed,
             train_auc=auc(s[train], flag[train]), test_auc=auc(s[test][pm], flag[test][pm]),
             cond=cm, cond_frame=cfm)
    if layer == "diff":   # movement AUC per display, including controls (static vs moving frames)
        r["mov_auc"] = {}
        for c in range(11):
            sel = test[d["body"][test] == c]
            r["mov_auc"][c] = auc(s[sel], d["mov"][sel])
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=22); ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    D["d"] = load_data(("dinov2", "clip", "dinov2_pm", "pixels", "lowlevel"))
    srcs = range(1, 21)
    jobs = []
    for enc, n_pc, wh in itertools.product(["dinov2", "clip", "dinov2_pm", "pixels"], [8, 16, 32, 128], [True, False]):
        jobs += [("img", enc, n_pc, wh, 300, s, k) for s in srcs for k in range(a.seeds)]
    jobs += [("img", "lowlevel", 4, True, 300, s, k) for s in srcs for k in range(a.seeds)]
    for enc, n_pc in itertools.product(["dinov2", "clip", "pixels"], [8, 32]):
        jobs += [("probe", enc, n_pc, True, 0, s, 0) for s in srcs]
    for enc, n_pc in itertools.product(["dinov2", "clip"], [8, 32]):
        jobs += [("diff", enc, n_pc, True, 300, s, k) for s in srcs for k in range(a.seeds)]
    print(len(jobs), "jobs", flush=True)
    res = []
    with mp.get_context("fork").Pool(a.jobs) as p:
        for i, r in enumerate(p.imap_unordered(run, jobs)):
            res.append(r)
            if (i + 1) % 200 == 0: print(f"  {i+1}/{len(jobs)}", flush=True)
    json.dump(res, open(os.path.join(OUT, "e1_index.json"), "w"))


if __name__ == "__main__":
    main()
