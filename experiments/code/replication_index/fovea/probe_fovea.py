"""Diagnostic after the foveated result (added 19 Nov, after eval_fovea; not part of DESIGN.md's criterion).
Why does the attachment layer miss connection? Two linear probes (logistic regression, leave one source out):
  (1) information: trained directly on the control pair itself (stub vs gap stub; arm window vs hand window)
      -> is connection linearly decodable from the features at all?
  (2) transfer: trained on the paper displays (FB/UL vs DH), the STDP layer's own task, then applied to the
      controls -> is the failure specific to STDP, or does any learner trained on those displays miss it?
Features: fovea s = 2 (DINOv2 CLS), whole scene (DINOv2 CLS), both; PCA on training rows.
    python3 replication_index/fovea/probe_fovea.py
"""
import json, os
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from common_fovea import load_all, ci

OUTF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
C = {c: i for i, c in enumerate(ci.COND_ORDER)}


def feats(d, name, rows_fit, n_pc):
    blocks = {"fovea2": [d["fovea"][("dinov2", 2.0)]], "scene": [d["emb"]["dinov2"]],
              "both": [d["fovea"][("dinov2", 2.0)], d["emb"]["dinov2"]]}[name]
    Z = []
    for X in blocks:
        p = PCA(n_components=n_pc, random_state=0).fit(X[rows_fit])
        P = np.zeros((len(X), n_pc)); v = d["valid"]
        P[v] = p.transform(X[v]); mu, sd = P[rows_fit].mean(0), P[rows_fit].std(0) + 1e-8
        Z.append((P - mu) / sd)
    return np.concatenate(Z, 1)


def main():
    d = load_all()
    res = {}
    for name in ("fovea2", "scene", "both"):
        for n_pc in (8, 32):
            r = {}
            # (1) information: probe on the pair itself
            for pair, (pos, neg) in {"stub_vs_gap": ("hand_stub", "hand_gap_stub"),
                                     "armwin_vs_handwin": ("window_arm", "window_hand")}.items():
                aucs = []
                for src in range(1, 21):
                    sel = np.isin(d["body"], [C[pos], C[neg]])
                    tr = np.where(sel & (d["pose"] != src))[0]; te = np.where(sel & (d["pose"] == src))[0]
                    Z = feats(d, name, tr, n_pc); y = (d["body"] == C[pos]).astype(int)
                    clf = LogisticRegression(max_iter=3000).fit(Z[tr], y[tr])
                    aucs.append(roc_auc_score(y[te], clf.predict_proba(Z[te])[:, 1]))
                r[f"info_{pair}"] = float(np.mean(aucs))
            # (2) transfer: trained on the paper displays (attached vs DH), scored on the controls
            sc = {k: [] for k in ("stub", "gap", "armwin", "handwin", "FB", "DH")}
            for src in range(1, 21):
                tr, te = ci.split(d, src) if hasattr(ci, "split") else (None, None)
                Z = feats(d, name, tr, n_pc)
                clf = LogisticRegression(max_iter=3000).fit(Z[tr], d["attached"][tr])
                p = clf.predict_proba(Z)[:, 1]
                for k, c in (("stub", "hand_stub"), ("gap", "hand_gap_stub"), ("armwin", "window_arm"),
                             ("handwin", "window_hand"), ("FB", "full_body"), ("DH", "detached_hand_silhouette")):
                    sc[k].append(p[te][d["body"][te] == C[c]].mean())
            m = {k: float(np.mean(v)) for k, v in sc.items()}
            r["transfer"] = m
            r["transfer_stub_minus_gap"] = m["stub"] - m["gap"]
            r["transfer_arm_minus_hand"] = m["armwin"] - m["handwin"]
            res[f"{name}_{n_pc}"] = r
            print(f"{name:<7}{n_pc:>3} PCs | info AUC stub/gap {r['info_stub_vs_gap']:.3f} armwin/handwin {r['info_armwin_vs_handwin']:.3f}"
                  f" | paper-trained probe: FB {m['FB']:.2f} DH {m['DH']:.2f} stub {m['stub']:.2f} gap {m['gap']:.2f} "
                  f"armwin {m['armwin']:.2f} handwin {m['handwin']:.2f}", flush=True)
    os.makedirs(OUTF, exist_ok=True)
    json.dump(res, open(os.path.join(OUTF, "probe_fovea.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
