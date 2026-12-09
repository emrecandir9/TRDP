"""Foveated measures 2-4 (DESIGN.md): participants, controls with bootstrap, like-for-like on the paper displays.
Participants: e2_index assignment (32, gender-matched, one held-out source each), attachment layer seed = k as
in e2_index; m (movement layer) taken unchanged from participants_v1.npz. Saved as out/participants_fov_<v>.npz
in replication_index/out so the existing scorers can read them.
    python3 replication_index/fovea/eval_fovea.py --jobs 20 --reps 50
"""
import argparse, json, multiprocessing as mp, os, sys
import numpy as np
from common_fovea import load_all, encode_blocks, VARIANTS, ci
from common_index import split, train_layer, evidence, simulate, make_pool, SHORT
sys.path.insert(0, os.path.join(os.path.dirname(ci.HERE), "replication"))
import e3_session as e3
from e2_index import assignment
from score_emre_criteria import boot_index
from score_paired import verdicts

D = {}
OUTF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def participant(job):
    variant, (k, src, gender) = job
    d = D["d"]
    train, test = split(d, src)
    win = train_layer(encode_blocks(d, variant, train), train, 300, seed=k)
    a = evidence(win, d["attached"], train, 300)
    return variant, k, a[test]


def deltas(P, d, TH, R2):
    Dl = np.zeros((len(P["participant"]), 10))
    for i in range(len(P["participant"])):
        t, a, m = P["test"][i], P["a"][i], P["m"][i]
        r = simulate(np.clip(a * (1 + m), 0, 2), TH) / R2
        for c in range(10):
            b = d["body"][t] == c
            Dl[i, c] = r[b & (d["mov"][t] == 1)].mean() - r[b & (d["mov"][t] == 0)].mean()
    return Dl


def session(job):
    name, rep = job
    rng = np.random.default_rng(30000 + rep)       # same seeds as score_paired
    df, _ = e3.preprocess(e3.session(D[name], D["d"], "gated", 0.465, 0.0, 0.0, rng, noise=D["N"]))
    return name, [v[2] for v in verdicts(df)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=20); ap.add_argument("--reps", type=int, default=50)
    a = ap.parse_args()
    d = load_all(); D["d"] = d
    V1 = dict(np.load(os.path.join(ci.OUT, "participants_v1.npz"), allow_pickle=True))
    A = assignment()
    assert (V1["participant"] == [x[0] for x in A]).all() and (V1["pose"] == [x[1] for x in A]).all()
    with mp.get_context("fork").Pool(a.jobs) as p:
        R = p.map(participant, [(v, x) for v in VARIANTS for x in A])
    for v in VARIANTS:
        P = dict(V1)
        P["a"] = np.array([r[2] for r in sorted([r for r in R if r[0] == v], key=lambda r: r[1])], dtype=object)
        np.savez(os.path.join(ci.OUT, f"participants_fov_{v}.npz"), **P)
        D[v] = P
    # controls (noise-free), hierarchical bootstrap
    TH, _ = make_pool(12); R2 = simulate(np.array([2.0]), TH)[0]
    rng = np.random.default_rng(0)
    B = boot_index(V1["pose"], rng)
    Dl = {v: deltas(D[v], d, TH, R2) for v in VARIANTS}
    Dl["v1"] = deltas(V1, d, TH, R2)
    pairs = lambda X: (X[:, 4] - X[:, 5], X[:, 6] - X[:, 7])
    ctrl = {}
    for v, X in Dl.items():
        sg, ah = pairs(X)
        ci_ = lambda x: [float(np.percentile([x[ix].mean() for ix in B], q)) for q in (2.5, 97.5)]
        L = pairs(Dl["FP2_low"])
        ctrl[v] = dict(delta={SHORT[c]: float(X[:, c].mean()) for c in range(10)},
                       stub_gap=float(sg.mean()), stub_gap_ci=ci_(sg), arm_hand=float(ah.mean()), arm_hand_ci=ci_(ah),
                       minus_low=dict(stub=ci_(sg - L[0]), win=ci_(ah - L[1])),
                       S1=float(X[:, 2].mean() / ((X[:, 0].mean() + X[:, 1].mean()) / 2)),
                       S2=float(X[:, 1].mean() / X[:, 0].mean()))
    # like-for-like on the paper displays
    D["N"] = e3.load_noise(os.path.join(ci.OUT, "noise_human.json"))
    with mp.get_context("fork").Pool(a.jobs) as p:
        S = p.map(session, [(v, k) for v in VARIANTS for k in range(a.reps)])
    H = json.load(open(os.path.join(ci.OUT, "score_paired.json")))
    target = np.array([h["verdict"] for h in H["human_paired"]]); eff = target != 0
    lfl = {}
    for v in VARIANTS:
        M = (np.array([x for n, x in S if n == v]) == target).mean(0)
        lfl[v] = dict(effects=float(M[eff].sum()), nulls=float(M[~eff].sum()))
    e1 = json.load(open(os.path.join(OUTF, "e1_fovea.json")))
    auc = {v: float(np.mean([r["test_auc"] for r in e1 if r["variant"] == v])) for v in VARIANTS}
    verdict = {}
    for v in VARIANTS:
        c, l = ctrl[v], lfl[v]
        verdict[v] = dict(stub_pass=c["stub_gap_ci"][0] > 0, win_pass=c["arm_hand_ci"][0] > 0,
                          paper_kept=auc[v] >= 0.95 and l["effects"] >= 3.5,
                          beats_low=c["minus_low"]["stub"][0] > 0 and c["minus_low"]["win"][0] > 0)
        verdict[v]["passes"] = all(verdict[v][k] for k in ("stub_pass", "win_pass", "paper_kept"))
    json.dump(dict(controls=ctrl, like_for_like=lfl, auc=auc, verdict=verdict), open(os.path.join(OUTF, "eval_fovea.json"), "w"),
              indent=1, default=bool)
    print(f"{'variant':<9} {'AUC':>5} | {'stub-gap [CI]':<24} {'arm-hand [CI]':<24} | S1    S2   | effects nulls | pass")
    for v in ["v1"] + list(VARIANTS):
        c = ctrl[v]
        line = (f"{v:<9} {auc.get(v, float('nan')):5.3f} | {c['stub_gap']:+.2f} [{c['stub_gap_ci'][0]:+.2f}, {c['stub_gap_ci'][1]:+.2f}]"
                f"{'':6} {c['arm_hand']:+.2f} [{c['arm_hand_ci'][0]:+.2f}, {c['arm_hand_ci'][1]:+.2f}]{'':6} | {c['S1']:.2f} {c['S2']:.2f} |")
        if v in lfl:
            line += f" {lfl[v]['effects']:.2f}  {lfl[v]['nulls']:.2f} | {verdict[v]}"
        print(line)


if __name__ == "__main__":
    main()
