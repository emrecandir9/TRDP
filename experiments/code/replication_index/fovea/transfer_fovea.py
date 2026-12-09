"""Follow-up F2 (DESIGN.md change log): cross-pair transfer. Learn connection from the paper displays plus one
control pair (labelled by physical connection), test on the other pair, never seen in training.
    python3 replication_index/fovea/transfer_fovea.py --jobs 20
"""
import argparse, json, multiprocessing as mp, os
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import common_fovea as cf
from common_fovea import load_all, encode_blocks, ci
from common_index import train_layer, evidence, simulate, make_pool, SHORT
from e2_index import assignment
from score_emre_criteria import boot_index

cf.VARIANTS["S"] = [("scene", "dinov2", None)]          # v1's input through the same block encoder
C = {c: i for i, c in enumerate(ci.COND_ORDER)}
PAIRS = {"stub": ("hand_stub", "hand_gap_stub"), "window": ("window_arm", "window_hand")}
OTHER = {"stub": "window", "window": "stub"}
D = {}
OUTF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def rows(d, src, pair):
    con, dis = PAIRS[pair]
    trainable = d["paper"] | np.isin(d["body"], [C[con], C[dis]])
    train = np.where((d["pose"] != src) & trainable)[0]
    test = np.where(d["pose"] == src)[0]
    flag = d["attached"].copy()
    flag[d["body"] == C[con]] = 1.0; flag[d["body"] == C[dis]] = 0.0
    return train, test, flag


def stdp_job(job):
    variant, pair, (k, src, g) = job
    d = D["d"]
    train, test, flag = rows(d, src, pair)
    win = train_layer(encode_blocks(d, variant, train), train, 300, seed=k)
    a = evidence(win, flag, train, 300)
    pm = d["paper"][test]
    return variant, pair, k, a[test], roc_auc_score(d["attached"][test][pm], a[test][pm])


def probe_job(job):
    variant, pair, (k, src, g) = job
    d = D["d"]
    train, test, flag = rows(d, src, pair)
    Zs = []
    for s_, enc, sc in cf.VARIANTS[variant]:
        X = cf.block(d, s_, enc, sc); v = d["valid"]
        p = PCA(n_components=8, random_state=0).fit(X[train]); P = np.zeros((len(X), 8)); P[v] = p.transform(X[v])
        Zs.append((P - P[train].mean(0)) / (P[train].std(0) + 1e-8))
    Z = np.concatenate(Zs, 1)
    s = LogisticRegression(max_iter=3000).fit(Z[train], flag[train]).predict_proba(Z)[:, 1]
    return variant, pair, k, s[test], None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=20)
    a = ap.parse_args()
    d = load_all(); D["d"] = d
    A = assignment()
    V1 = dict(np.load(os.path.join(ci.OUT, "participants_v1.npz"), allow_pickle=True))
    jobs = [(v, p, x) for v in ("S", "FP2") for p in PAIRS for x in A]
    with mp.get_context("fork").Pool(a.jobs) as pool:
        RS = pool.map(stdp_job, jobs)
        RP = pool.map(probe_job, jobs)
    TH, _ = make_pool(12); R2 = simulate(np.array([2.0]), TH)[0]
    B = boot_index(V1["pose"], np.random.default_rng(0))
    ci_ = lambda x: [float(np.percentile([x[ix].mean() for ix in B], q)) for q in (2.5, 97.5)]
    out = {}
    for learner, R in (("stdp", RS), ("probe", RP)):
        for v in ("S", "FP2"):
            for p in PAIRS:
                rr = sorted([r for r in R if r[0] == v and r[1] == p], key=lambda r: r[2])
                Dl = np.zeros((32, 10)); Am = np.zeros((32, 10))
                for i, r in enumerate(rr):
                    t, aa, m = V1["test"][i], r[3], V1["m"][i]
                    rate = simulate(np.clip(aa * (1 + m), 0, 2), TH) / R2
                    for c in range(10):
                        b = d["body"][t] == c
                        Dl[i, c] = rate[b & (d["mov"][t] == 1)].mean() - rate[b & (d["mov"][t] == 0)].mean()
                        Am[i, c] = aa[b].mean()
                diff = {"stub": Dl[:, 4] - Dl[:, 5], "window": Dl[:, 6] - Dl[:, 7]}
                o = OTHER[p]
                key = f"{learner}_{v}_train-{p}"
                out[key] = dict(test_pair=o, test_diff=float(diff[o].mean()), test_ci=ci_(diff[o]),
                                trained_diff=float(diff[p].mean()), trained_ci=ci_(diff[p]),
                                a={SHORT[c]: float(Am[:, c].mean()) for c in range(10)},
                                S1=float(Dl[:, 2].mean() / ((Dl[:, 0].mean() + Dl[:, 1].mean()) / 2)),
                                paper_auc=float(np.mean([r[4] for r in rr])) if rr[0][4] is not None else None)
                out[key]["passes"] = bool(out[key]["test_ci"][0] > 0 and (out[key]["paper_auc"] or 1) >= 0.95)
    os.makedirs(OUTF, exist_ok=True)
    json.dump(out, open(os.path.join(OUTF, "transfer_fovea.json"), "w"), indent=1)
    print(f"{'run':<26}{'test pair':<9} {'untrained-pair diff [CI]':<26} {'trained pair':<8} | a: stub gap armwin handwin DHrect | AUC  S1   pass")
    for k, o in out.items():
        a_ = o["a"]
        print(f"{k:<26}{o['test_pair']:<9} {o['test_diff']:+.2f} [{o['test_ci'][0]:+.2f}, {o['test_ci'][1]:+.2f}]{'':7} {o['trained_diff']:+.2f}    | "
              f"{a_['stub']:.2f} {a_['gapstub']:.2f} {a_['armwin']:.2f} {a_['handwin']:.2f} {a_['DHrect']:.2f} | "
              f"{(o['paper_auc'] or float('nan')):.3f} {o['S1']:.2f} {o['passes']}")


if __name__ == "__main__":
    main()
