"""Questionnaire as a second target (idea 3). Human data: the paper's OSF deposit (Embodiment_Quesionnaire.csv,
MEPs_amplitude.csv), 32 participants; questionnaire filled once per display block (Likert -3..3).

A  Group pattern: item means per display, paired Wilcoxon at N = 32 (Holm over the 3 display pairs), and the
   scale-free display ratio R = (UL - DH) / (FB - DH) with a participant bootstrap CI. Composites follow the
   paper's Table 1: ownership Q1, Q4; agency Q2, -Q6; disownership Q3, Q5, Q7 (the paper's mediation used Q1
   alone and the disownership index).
B  MEP facilitation per participant x display: FDI z(moving) - z(static), paper preprocessing; its ratio R.
   Dissociation: R_MEP - R_Q, participant bootstrap.
C  Coupling across participants: does a person's questionnaire score predict their own facilitation?
   within-display correlations, difference scores (FB - UL, FB - DH), within-participant regression with
   participant fixed effects (cluster bootstrap), and the split-half reliability of the facilitation.
   Also the paper-style regression with trials as units, to show what treating trials as independent does.
D  Model readouts (no fitting): block means of the attachment evidence a (the MEP gate) and of the full-body
   evidence f (second STDP readout of the image layer), their ratios R, for v1, v1_clip, v1_low, oracle.
E  Questionnaire-gated model: virtual participant k gets the gate of real participant k+1, a = that
   participant's anchored score for the display (Q - mean DH) / (mean FB - mean DH), clipped to [0, 2]; m from v1.
   Simulated with the human noise (g = 0.465) and scored like-for-like (score_paired.verdicts); also the
   coupling statistic of C in each simulated session.
    python3 replication_index/q_target.py --reps 50 --jobs 20
"""
import argparse, json, multiprocessing as mp, os, sys, warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import wilcoxon, pearsonr
import common_index as ci
sys.path.insert(0, os.path.join(os.path.dirname(ci.HERE), "replication"))
import e3_session as e3
from calibrate_noise import DEPOSIT, COND
from score_paired import verdicts

warnings.filterwarnings("ignore")
QFILE = os.path.join(os.path.dirname(DEPOSIT), "Embodiment_Quesionnaire.csv")
QCOL = {"FB": "FullBody", "UL": "UpperLimb", "DH": "HandDetached"}
DISP = ["FB", "UL", "DH"]
NB = 5000
G = {}


def questionnaire():
    q = pd.read_csv(QFILE).sort_values("ID").reset_index(drop=True)
    S = {}
    for i in range(1, 8):
        S[f"Q{i}"] = {c: q[f"Q{i}_{v}"].values.astype(float) for c, v in QCOL.items()}
    S["ownership"] = {c: (S["Q1"][c] + S["Q4"][c]) / 2 for c in DISP}
    S["agency"] = {c: (S["Q2"][c] - S["Q6"][c]) / 2 for c in DISP}
    S["disownership"] = {c: (S["Q3"][c] + S["Q5"][c] + S["Q7"][c]) / 3 for c in DISP}
    return q.ID.values, S


def facilitation():
    d = pd.read_csv(DEPOSIT)
    df = pd.DataFrame(dict(pid=d.ID, block=0, cond=d.Condition.map(COND).astype(object), mov=d.Type.astype(int),
                           muscle=d.Muscle.astype(object), mep=d["Amplitude (millivolt)"].astype(float)))
    df, _ = e3.preprocess(df)
    return df


def fac_table(df):
    f = df[df.muscle == "FDI"].groupby(["pid", "cond", "mov"]).z.mean().unstack("mov")
    return (f[1] - f[0]).unstack("cond")[DISP]          # rows pid, cols display


def ratio(x):   # x: dict display -> per-participant array (or a DataFrame)
    m = {c: np.mean(x[c]) for c in DISP}
    return (m["UL"] - m["DH"]) / (m["FB"] - m["DH"])


def boot(fn, n, rng):
    return np.array([fn(rng.integers(0, n, n)) for _ in range(NB)])


def ci95(v):
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(o):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1, run)
    return adj.tolist()


def part_A(S, rng):
    out = {}
    for k, v in S.items():
        ps = [wilcoxon(v[a], v[b]).pvalue for a, b in (("FB", "UL"), ("FB", "DH"), ("UL", "DH"))]
        bs = boot(lambda ix: ratio({c: v[c][ix] for c in DISP}), 32, rng)
        out[k] = dict(mean={c: float(v[c].mean()) for c in DISP}, p_holm=dict(zip(["FB-UL", "FB-DH", "UL-DH"], holm(ps))),
                      R=float(ratio(v)), R_ci=ci95(bs))
    return out


def part_B(F, S, rng):
    Fd = {c: F[c].values for c in DISP}
    R_mep = ratio(Fd)
    out = dict(mean={c: float(Fd[c].mean()) for c in DISP}, R=float(R_mep),
               R_ci=ci95(boot(lambda ix: ratio({c: Fd[c][ix] for c in DISP}), 32, rng)), dissociation={})
    for k in ("Q1", "ownership", "disownership", "agency"):
        bs = boot(lambda ix: ratio({c: Fd[c][ix] for c in DISP}) - ratio({c: S[k][c][ix] for c in DISP}), 32, rng)
        out["dissociation"][k] = dict(diff=float(R_mep - ratio(S[k])), ci=ci95(bs))
    return out


def coupling(Fd, Q):
    """correlations across participants; Fd, Q: dict display -> array (same participant order)."""
    r = {f"within_{c}": float(pearsonr(Q[c], Fd[c])[0]) for c in DISP}
    for a, b in (("FB", "UL"), ("FB", "DH"), ("UL", "DH")):
        r[f"diff_{a}-{b}"] = float(pearsonr(Q[a] - Q[b], Fd[a] - Fd[b])[0])
    return r


def fe_slope(Fd, Q, ix=None):
    n = len(Fd["FB"]); ix = np.arange(n) if ix is None else ix
    rows = [dict(pid=j, cond=c, F=Fd[c][i], Q=Q[c][i]) for j, i in enumerate(ix) for c in DISP]
    x = pd.DataFrame(rows)
    x["cond"], x["pid"] = x.cond.astype(object), x.pid.astype(object)
    m = smf.ols("F ~ Q + C(cond) + C(pid)", x).fit()
    return float(m.params["Q"])


def part_C(df, F, S, rng):
    Fd = {c: F[c].values for c in DISP}
    out = {}
    for k in ("Q1", "disownership", "ownership"):
        Q = S[k]
        bs = np.array([fe_slope(Fd, Q, rng.integers(0, 32, 32)) for _ in range(1000)])
        out[k] = dict(coupling=coupling(Fd, Q), fe_slope=fe_slope(Fd, Q), fe_slope_ci=ci95(bs))
    # split-half reliability of facilitation (odd / even trials within each cell), Spearman-Brown
    x = df[df.muscle == "FDI"].copy()
    x["half"] = x.groupby(["pid", "cond", "mov"]).cumcount() % 2
    h = x.groupby(["half", "pid", "cond", "mov"]).z.mean().unstack("mov")
    fh = (h[1] - h[0]).unstack("cond")
    rel = {}
    for c in DISP:
        r = pearsonr(fh.loc[0][c], fh.loc[1][c])[0]; rel[c] = float(2 * r / (1 + r))
    for a, b in (("FB", "UL"), ("FB", "DH")):
        r = pearsonr(fh.loc[0][a] - fh.loc[0][b], fh.loc[1][a] - fh.loc[1][b])[0]; rel[f"{a}-{b}"] = float(2 * r / (1 + r))
    out["reliability_facilitation"] = rel
    # paper-style: trials as units, questionnaire constant within block
    q = pd.read_csv(QFILE)
    long = [dict(pid=p, cond=c, Q1=q.loc[q.ID == p, f"Q1_{QCOL[c]}"].iloc[0]) for p in q.ID for c in DISP]
    t = x.merge(pd.DataFrame(long), on=["pid", "cond"])
    t["cond"] = t.cond.astype(object)
    m = smf.ols("z ~ Q1 * mov", t).fit()
    out["paper_style_trials"] = dict(coef_Q1_x_mov=float(m.params["Q1:mov"]), z=float(m.tvalues["Q1:mov"]),
                                     coef_Q1=float(m.params["Q1"]), z_Q1=float(m.tvalues["Q1"]), n=int(len(t)))
    pm = F.stack().rename("F").reset_index().merge(pd.DataFrame(long), on=["pid", "cond"])
    m2 = smf.ols("F ~ Q1", pm).fit()
    out["participant_level_same_model"] = dict(coef_Q1=float(m2.params["Q1"]), z=float(m2.tvalues["Q1"]), n=int(len(pm)))
    return out


def part_D(d):
    out = {}
    for v in ("v1", "v1_clip", "v1_low", "oracle"):
        P = np.load(os.path.join(ci.OUT, f"participants_{v}.npz"), allow_pickle=True)
        A = {c: [] for c in DISP}; Fv = {c: [] for c in DISP}
        for i in range(len(P["participant"])):
            t = P["test"][i]
            for j, c in enumerate(DISP):
                s = d["body"][t] == j
                A[c].append(P["a"][i][s].mean()); Fv[c].append(P["f"][i][s].mean())
        A = {c: np.array(x) for c, x in A.items()}; Fv = {c: np.array(x) for c, x in Fv.items()}
        out[v] = dict(a=dict(mean={c: float(A[c].mean()) for c in DISP}, R=float(ratio(A))),
                      f=dict(mean={c: float(Fv[c].mean()) for c in DISP}, R=float(ratio(Fv))),
                      mix=dict(R=float(ratio({c: (A[c] + Fv[c]) / 2 for c in DISP}))))
    return out


def make_qgate(d, S, key):
    """participants file whose a is the matched real participant's anchored score; m, f from v1."""
    P = dict(np.load(os.path.join(ci.OUT, "participants_v1.npz"), allow_pickle=True))
    Q = S[key]; lo, hi = Q["DH"].mean(), Q["FB"].mean()
    a_new = []
    for i, k in enumerate(P["participant"]):
        t = P["test"][i]; a = np.zeros(len(t))
        for j, c in enumerate(DISP):
            a[d["body"][t] == j] = np.clip((Q[c][int(k)] - lo) / (hi - lo), 0, 2)
        a_new.append(a)
    P["a"] = np.array(a_new, dtype=object)
    return P


def one(job):
    name, rep = job
    rng = np.random.default_rng(40000 + rep)
    df, _ = e3.preprocess(e3.session(G[name], G["d"], "gated", 0.465, 0.0, 0.0, rng, noise=G["N"]))
    v = [x[2] for x in verdicts(df)]
    F = fac_table(df)
    Fd = {c: F[c].values for c in DISP}
    Q = {c: G["S"]["Q1"][c][F.index.values.astype(int)] for c in DISP}   # virtual k <-> real k+1
    return name, v, coupling(Fd, Q), float(ratio(Fd))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--jobs", type=int, default=20)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    ids, S = questionnaire()
    assert (ids == np.arange(1, 33)).all()
    df = facilitation()
    F = fac_table(df)
    assert (F.index.values == ids).all()
    out = dict(A=part_A(S, rng), B=part_B(F, S, rng), C=part_C(df, F, S, rng))
    d = ci.load_data(("dinov2", "clip"))
    out["D"] = part_D(d)
    # E: simulations
    G.update(d=d, S=S, N=e3.load_noise(os.path.join(ci.OUT, "noise_human.json")))
    G["v1"] = dict(np.load(os.path.join(ci.OUT, "participants_v1.npz"), allow_pickle=True))
    G["qgate_Q1"] = make_qgate(d, S, "Q1")
    G["qgate_dis"] = make_qgate(d, S, "disownership")
    # the virtual participant index k must map to real participant k+1 in the coupling statistic
    for nm in ("v1", "qgate_Q1", "qgate_dis"):
        G[nm]["participant"] = np.asarray(G[nm]["participant"])
    with mp.get_context("fork").Pool(a.jobs) as pool:
        R = pool.map(one, [(n, k) for n in ("v1", "qgate_Q1", "qgate_dis") for k in range(a.reps)])
    S_h = json.load(open(os.path.join(ci.OUT, "score_paired.json")))
    target = np.array([h["verdict"] for h in S_h["human_paired"]]); eff = target != 0
    human_c = out["C"]["Q1"]["coupling"]
    out["E"] = {}
    for n in ("v1", "qgate_Q1", "qgate_dis"):
        V = np.array([v for m, v, _, _ in R if m == n]); C = [c for m, _, c, _ in R if m == n]
        per = (V == target).mean(0)
        out["E"][n] = dict(effects=float(per[eff].sum()), nulls=float(per[~eff].sum()), per_pair=per.tolist(),
                           R_mep_mean=float(np.mean([r for m, _, _, r in R if m == n])),
                           coupling_mean={k: float(np.mean([c[k] for c in C])) for k in human_c},
                           coupling_ci={k: ci95([c[k] for c in C]) for k in human_c})
    json.dump(out, open(os.path.join(ci.OUT, "q_target.json"), "w"), indent=1)

    print("A. questionnaire (mean FB/UL/DH | Holm p FB-UL FB-DH UL-DH | R [CI])")
    for k, v in out["A"].items():
        print(f"  {k:<13}" + " ".join(f"{v['mean'][c]:+.2f}" for c in DISP) + " | " +
              " ".join(f"{p:.3f}" for p in v["p_holm"].values()) + f" | R {v['R']:.2f} [{v['R_ci'][0]:.2f}, {v['R_ci'][1]:.2f}]")
    B = out["B"]
    print(f"B. FDI facilitation (z) " + " ".join(f"{c} {B['mean'][c]:+.3f}" for c in DISP) + f" | R {B['R']:.2f} [{B['R_ci'][0]:.2f}, {B['R_ci'][1]:.2f}]")
    for k, v in B["dissociation"].items():
        print(f"   R_MEP - R_{k}: {v['diff']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]")
    print("C. coupling across participants")
    for k in ("Q1", "disownership", "ownership"):
        v = out["C"][k]
        print(f"  {k:<13}" + " ".join(f"{n} {r:+.2f}" for n, r in v["coupling"].items()) +
              f" | FE slope {v['fe_slope']:+.3f} [{v['fe_slope_ci'][0]:+.3f}, {v['fe_slope_ci'][1]:+.3f}]")
    print("  reliability of facilitation:", {k: round(x, 2) for k, x in out["C"]["reliability_facilitation"].items()})
    print("  paper-style, trials as units:", {k: round(x, 4) if isinstance(x, float) else x for k, x in out["C"]["paper_style_trials"].items()})
    print("  participant level, same model:", {k: round(x, 4) if isinstance(x, float) else x for k, x in out["C"]["participant_level_same_model"].items()})
    print("D. model readouts R: " + " | ".join(f"{v}: a {x['a']['R']:.2f} f {x['f']['R']:.2f} mix {x['mix']['R']:.2f}" for v, x in out["D"].items()))
    print("E. like-for-like (effects /4, nulls /14, mean R_MEP, coupling diff_FB-UL / diff_FB-DH)")
    for n, v in out["E"].items():
        print(f"  {n:<10} {v['effects']:.2f} {v['nulls']:.2f} | R {v['R_mep_mean']:.2f} | "
              f"{v['coupling_mean']['diff_FB-UL']:+.2f} {v['coupling_ci']['diff_FB-UL']} / {v['coupling_mean']['diff_FB-DH']:+.2f}")
    print("  human coupling:", {k: round(x, 2) for k, x in human_c.items()})


if __name__ == "__main__":
    main()
