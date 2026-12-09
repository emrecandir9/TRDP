"""Score the index participants with Emre's frozen criteria (docs/analysis-spec.md §5.2, freeze-2026-11-11).

Noise-free gated-circuit readout as in controls_index.py: Delta(x) = mean r(a(1+m))/r(2) over moving frames minus
over static frames of display x, per participant (32 participants, each holding out one of the 20 sources).
Units are normalised rates, not Emre's spikes, so only signs, ratios and interval tests are comparable.

Analogues of his criteria:
  P1  C = mean(D_FB, D_UL) - D_DH > 0, 95% interval excludes 0
  P2  D_FB > 0 and D_UL > 0, each interval excludes 0
  P3  C > 0 in >= 80% of participants (his: of initialisations)
  S1  D_DH / mean(D_FB, D_UL) within the human interval [-0.67, 0.38]
  S2  D_UL / D_FB within the human interval [0.34, 1.78]
  S3a (stub - gap stub) and (arm window - hand window) each exceed the low-level variant's (v1_low), paired
      interval excluding 0 (his comparison model is the refitted visible-area gate)
Intervals: hierarchical bootstrap, sources resampled, then participants within source (5000 draws).
    python3 replication_index/score_emre_criteria.py
"""
import json, os
import numpy as np
from common_index import load_data, simulate, make_pool, OUT, SHORT

S1_HUMAN, S2_HUMAN = (-0.67, 0.38), (0.34, 1.78)
VARIANTS = ["v1", "v1_clip", "v1_low", "v1_rand", "v0", "v1_shuf", "oracle", "rule"]
NB = 5000


def deltas(v, d, TH, R2):
    P = np.load(os.path.join(OUT, f"participants_{v}.npz"), allow_pickle=True)
    D = np.zeros((len(P["participant"]), 11))
    for i in range(len(P["participant"])):
        t, a, m = P["test"][i], P["a"][i], P["m"][i]
        r = simulate(np.clip(a * (1 + m), 0, 2), TH) / R2
        for c in range(11):
            b = d["body"][t] == c
            D[i, c] = r[b & (d["mov"][t] == 1)].mean() - r[b & (d["mov"][t] == 0)].mean()
    return D, P["pose"]


def boot_index(pose, rng):
    srcs = np.unique(pose)
    by = {s: np.where(pose == s)[0] for s in srcs}
    out = []
    for _ in range(NB):
        pick = rng.choice(srcs, len(srcs))
        out.append(np.concatenate([rng.choice(by[s], len(by[s])) for s in pick]))
    return out


def stats(D):
    fb, ul, dh = D[:, 0], D[:, 1], D[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return dict(C=(fb + ul).mean() / 2 - dh.mean(), FB=fb.mean(), UL=ul.mean(), DH=dh.mean(),
                    S1=dh.mean() / ((fb.mean() + ul.mean()) / 2), S2=ul.mean() / fb.mean(),
                    stub_gap=(D[:, 4] - D[:, 5]).mean(), arm_hand=(D[:, 6] - D[:, 7]).mean())


def main():
    TH, _ = make_pool(12)
    R2 = simulate(np.array([2.0]), TH)[0]
    d = load_data(("dinov2",))
    rng = np.random.default_rng(0)
    Ds, pose = {}, None
    for v in VARIANTS:
        Ds[v], p = deltas(v, d, TH, R2)
        assert pose is None or (p == pose).all()
        pose = p
    B = boot_index(pose, rng)
    res = {}
    for v in VARIANTS:
        D = Ds[v]
        pt = stats(D)
        bs = {k: np.array([stats(D[ix])[k] for ix in B]) for k in pt}
        ci = {k: [float(np.nanpercentile(bs[k], 2.5)), float(np.nanpercentile(bs[k], 97.5))] for k in pt}
        C_i = (D[:, 0] + D[:, 1]) / 2 - D[:, 2]
        r = dict(point={k: float(x) for k, x in pt.items()}, ci=ci, C_pos_frac=float((C_i > 0).mean()))
        r["P1"] = ci["C"][0] > 0
        r["P2"] = ci["FB"][0] > 0 and ci["UL"][0] > 0
        r["P3"] = r["C_pos_frac"] >= 0.8
        r["S1"] = S1_HUMAN[0] <= pt["S1"] <= S1_HUMAN[1]
        r["S2"] = pt["FB"] > 0 and S2_HUMAN[0] <= pt["S2"] <= S2_HUMAN[1]
        if v != "v1_low":
            L = Ds["v1_low"]
            dif = {"stub": (D[:, 4] - D[:, 5]) - (L[:, 4] - L[:, 5]), "win": (D[:, 6] - D[:, 7]) - (L[:, 6] - L[:, 7])}
            dci = {k: [float(np.percentile([x[ix].mean() for ix in B], q)) for q in (2.5, 97.5)] for k, x in dif.items()}
            r["S3a_minus_low"] = {k: dict(mean=float(x.mean()), ci=dci[k]) for k, x in dif.items()}
            r["S3a"] = dci["stub"][0] > 0 and dci["win"][0] > 0
        res[v] = r
    json.dump(res, open(os.path.join(OUT, "emre_criteria_index.json"), "w"), indent=1, default=bool)
    f = lambda k, r: f"{r['point'][k]:+.2f} [{r['ci'][k][0]:+.2f}, {r['ci'][k][1]:+.2f}]"
    for v, r in res.items():
        print(f"{v:<8} C {f('C', r)} FB {f('FB', r)} UL {f('UL', r)} DH {f('DH', r)} | S1 {r['point']['S1']:.2f} "
              f"S2 {r['point']['S2']:.2f} | C>0 {r['C_pos_frac']:.0%} | stub-gap {f('stub_gap', r)} arm-hand {f('arm_hand', r)}")
        print("         " + " ".join(f"{k}={'met' if r[k] else 'NOT'}" for k in ["P1", "P2", "P3", "S1", "S2", "S3a"] if k in r)
              + ("  S3a-low: " + "; ".join(f"{k} {x['mean']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]"
                                           for k, x in r["S3a_minus_low"].items()) if "S3a_minus_low" in r else ""))


if __name__ == "__main__":
    main()
