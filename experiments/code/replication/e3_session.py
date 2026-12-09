"""E3 (stage B): simulate the paper's TMS session on the virtual participants and analyse it like the paper.

Session (Methods, "VR action observation task"):
  * three blocks (Full Body, Upper Limb, Detached Hand), order counterbalanced over participants (6 orders);
  * 60 trials per block, 30 static and 30 moving, random order; frame 1 = static hand of a family,
    frame 2 = the same static hand (static trial) or its moving twin (moving trial); the TMS pulse falls on
    frame 2, so the network reads frame 2 (a from the image layer, m from the frame-difference layer);
  * families are drawn from the participant's held-out, gender-matched pose (no image was seen in training);
  * MEPs from two muscles: FDI (the observed index/thumb mover) and ADM (control).

MEP generation (assumptions fixed before running, all reported; none fitted to the paper's numbers):
  FDI  = 1.5 mV * gain_p * (1 + g * r(drive) / r(2)) * noise     drive = circuit hypothesis (gated by default)
  ADM  = 0.75 mV * gain_p * (1 + s * g * r(drive) / r(2)) * noise  s = 0: no visual drive (muscle-specific)
  gain_p ~ logN(0, 0.3) per participant; noise ~ logN(0, cv) per trial; r = the LIF motor pool of motor_pool.py.
  Defaults: g = 0.30 (a 30 % maximum facilitation), cv = 0.35, s = 0. 1.5 mV is the paper's FDI amplitude at
  120 % rMT; the ADM amplitude, g and cv are our choices (typical action-observation and MEP-variability values).

Preprocessing (Methods, "Statistical analysis"): drop MEPs < 50 uV; drop MEPs beyond +-2 SD of each
participant x condition x movement x muscle cell; z-normalise within participant (all MEPs of the participant).

Analyses:
  A. 3 x 2 x 2 mixed model (random intercept per participant), coded like Table 2 (reference FB, static, ADM):
     sign and p < .05 of the 11 coefficients against Table 2.
  B. The 18 pairwise comparisons of Fig. 2 / Table 3 (movement effect per condition and muscle; condition
     differences per movement and muscle), Wald z from a cell-means mixed model, p < .05 two-sided,
     against the paper's pattern of significant / non-significant with direction.
  C. The ten FDI contrasts as fractions of the range (paper_stats.py, noise-free criterion +-0.15).
  D. Ownership proxy (block mean of a, one value per participant x condition, as the questionnaire after
     each block) and mediation: condition -> ownership -> FDI MEP (two regressions, as the paper's sureg;
     indirect effect = path a x path b, participant bootstrap CI).

    python replication/e3_session.py --variant v1 --hyp gated --reps 20
"""
import argparse
import json
import os
import sys
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common import load_data, simulate, make_pool, OUT

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper_stats import contrast_values, paper_fdi, CELLS  # noqa: E402

warnings.filterwarnings("ignore")
COND = ["FB", "UL", "DH"]
ORDERS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
TH, POOL = make_pool(12)
R2 = simulate(np.array([2.0]), TH)[0]

# Table 2: coefficient -> (sign, significant at p < .05)
TABLE2 = {
    "UL": (-1, False), "DH": (-1, False), "MOV": (1, False), "FDI": (1, True),
    "UL:MOV": (1, False), "DH:MOV": (-1, False), "UL:FDI": (-1, False), "DH:FDI": (-1, True),
    "MOV:FDI": (1, True), "UL:MOV:FDI": (-1, False), "DH:MOV:FDI": (-1, True)}
# Fig. 2 / Table 3: (muscle, kind, a, b) -> expected sign of (a - b); 0 = not significant
PAIRS = [
    ("FDI", "mov", "FB", None, +1), ("FDI", "mov", "UL", None, +1), ("FDI", "mov", "DH", None, 0),
    ("ADM", "mov", "FB", None, 0), ("ADM", "mov", "UL", None, +1), ("ADM", "mov", "DH", None, 0),
    ("FDI", "dy", "FB", "DH", +1), ("FDI", "dy", "UL", "DH", +1), ("FDI", "dy", "UL", "FB", 0),
    ("ADM", "dy", "FB", "DH", 0), ("ADM", "dy", "UL", "DH", +1), ("ADM", "dy", "UL", "FB", +1),
    ("FDI", "st", "FB", "DH", +1), ("FDI", "st", "UL", "DH", +1), ("FDI", "st", "UL", "FB", 0),
    ("ADM", "st", "FB", "DH", 0), ("ADM", "st", "UL", "DH", 0), ("ADM", "st", "UL", "FB", 0)]


def pair_name(p):
    mus, kind, a, b, _ = p
    return f"{mus} movement effect, {a}" if kind == "mov" else f"{mus} {'moving' if kind == 'dy' else 'static'}: {a} - {b}"


def drive(a, m, hyp):
    return {"gated": a * (1 + m), "graded": a * (1 + m), "graded_half": a * (1 + m), "additive": a + m, "embodiment": 2 * a,
            "resonance": 2 * m,
            # post hoc (19 Nov, after the human-noise calibration): only movement drives the muscle, and only
            # when the hand is attached; no static facilitation for attached displays
            "strict_gated": 2 * a * m}[hyp]


def _pair(rng, sd, r, size=None):
    """correlated (FDI, ADM) normal draws with SDs sd = (sF, sA) and correlation r."""
    z = rng.multivariate_normal([0, 0], [[1, r], [r, 1]], size=size)
    return z * np.asarray(sd)


def session(P, d, hyp, g, cv, s, rng, trials_per_type=30, noise=None):
    """noise=None: the original assumptions above (unchanged, so earlier results reproduce exactly).
    noise=dict: the noise structure measured in the paper's trials (replication_index/calibrate_noise.py):
      FDI = base_F * exp(u_F + v_F + w_F * mov + e_F) * (1 + g * r);  ADM likewise with base_A and s * g * r
      u participant, w participant movement-slope deviation, v block (display) offset, e trial noise
      (Student-t with df, scaled to sd), each drawn jointly for the two muscles with the measured correlation."""
    if noise is not None:
        return _session_human(P, d, hyp, g, s, rng, trials_per_type, noise)
    rows = []
    for i, k in enumerate(P["participant"]):
        test, a_img, m_img = P["test"][i], P["a"][i], P["m"][i]
        f_img = P["f"][i] if "f" in P.files else np.zeros(len(test))
        loc = {t: j for j, t in enumerate(test)}
        fam = d["family"][test]
        gain = np.exp(rng.normal(0, 0.3))
        order = ORDERS[k % 6]
        for blk, b in enumerate(order):
            stat = [t for t in test if d["body"][t] == b and d["mov"][t] == 0]
            twin_of = {(d["family"][t]): t for t in test if d["body"][t] == b and d["mov"][t] == 1}
            stat = [t for t in stat if d["family"][t] in twin_of]
            types = np.array([0] * trials_per_type + [1] * trials_per_type)
            rng.shuffle(types)
            pick = rng.choice(len(stat), size=len(types), replace=len(stat) < len(types))
            for tr, (mv, j) in enumerate(zip(types, pick)):
                img = stat[j] if mv == 0 else twin_of[d["family"][stat[j]]]
                a_, m_, f_ = a_img[loc[img]], m_img[loc[img]], f_img[loc[img]]
                r = simulate(np.array([np.clip(drive(a_, m_, hyp), 0, 2)]), TH)[0] / R2
                fdi = 1.5 * gain * (1 + g * r) * np.exp(rng.normal(0, cv))
                if hyp in ("graded", "graded_half"):
                    # E5, post hoc: movement drive spills to the control muscle when the hand is attached but
                    # not continuous with the viewer's body (specificity grows with full-body evidence f)
                    k_adm = 2.0 if hyp == "graded" else 1.0   # graded_half: spill-over at half strength
                    r_adm = simulate(np.array([np.clip(k_adm * a_ * m_ * (1 - f_), 0, 2)]), TH)[0] / R2
                    own = (a_ + f_) / 2
                else:
                    r_adm, own = s * r, a_
                adm = 0.75 * gain * (1 + g * r_adm) * np.exp(rng.normal(0, cv))
                for mus, v in (("FDI", fdi), ("ADM", adm)):
                    rows.append((k, blk, COND[b], mv, mus, v, a_, m_, own))
    df = pd.DataFrame(rows, columns=["pid", "block", "cond", "mov", "muscle", "mep", "a", "m", "own"])
    return df


def load_noise(path, t_tails=True):
    """noise dict from replication_index/out/noise_human.json."""
    N = json.load(open(path))
    F, A, X = N["FDI"], N["ADM"], N["cross_muscle"]
    return dict(base=(F["static_mV"]["DH"], A["static_mV"]["DH"]),   # DH static = no visual drive in the model
                part=(F["sd_part"], A["sd_part"]), slope=(F["sd_slope"], A["sd_slope"]),
                block=(F["sd_block"], A["sd_block"]), trial=(F["sd_trial"], A["sd_trial"]),
                r_part=X["r_participant"], r_slope=X["r_block"], r_block=X["r_block"],
                r_trial=X["r_trial_equal_count_cells"],
                # t degrees of freedom matched to the residual excess kurtosis, 6 / (df - 4); the ML t-fit
                # (df ~ 5.5) is pulled by the skewed lower tail and over-produces outliers in the recovery check
                df=4 + 6 / ((F["shape"]["excess_kurtosis"] + A["shape"]["excess_kurtosis"]) / 2) if t_tails else None)


def _session_human(P, d, hyp, g, s, rng, trials_per_type, N):
    rows = []
    trial_sd = np.asarray(N["trial"])
    for i, k in enumerate(P["participant"]):
        test, a_img, m_img = P["test"][i], P["a"][i], P["m"][i]
        loc = {t: j for j, t in enumerate(test)}
        u = _pair(rng, N["part"], N["r_part"])
        w = _pair(rng, N["slope"], N["r_slope"])
        order = ORDERS[k % 6]
        for blk, b in enumerate(order):
            v = _pair(rng, N["block"], N["r_block"])
            stat = [t for t in test if d["body"][t] == b and d["mov"][t] == 0]
            twin_of = {(d["family"][t]): t for t in test if d["body"][t] == b and d["mov"][t] == 1}
            stat = [t for t in stat if d["family"][t] in twin_of]
            types = np.array([0] * trials_per_type + [1] * trials_per_type)
            rng.shuffle(types)
            pick = rng.choice(len(stat), size=len(types), replace=len(stat) < len(types))
            e = _pair(rng, (1.0, 1.0), N["r_trial"], size=len(types))
            if N["df"] is not None:   # bivariate Student-t, unit variance
                e = e / np.sqrt(rng.chisquare(N["df"], size=(len(types), 1)) / N["df"]) * np.sqrt((N["df"] - 2) / N["df"])
            e = e * trial_sd
            for tr, (mv, j) in enumerate(zip(types, pick)):
                img = stat[j] if mv == 0 else twin_of[d["family"][stat[j]]]
                a_, m_ = a_img[loc[img]], m_img[loc[img]]
                r = simulate(np.array([np.clip(drive(a_, m_, hyp), 0, 2)]), TH)[0] / R2
                ln = u + v + w * mv + e[tr]
                fdi = N["base"][0] * np.exp(ln[0]) * (1 + g * r)
                adm = N["base"][1] * np.exp(ln[1]) * (1 + s * g * r)
                for mus, val in (("FDI", fdi), ("ADM", adm)):
                    rows.append((k, blk, COND[b], mv, mus, val, a_, m_, a_))
    return pd.DataFrame(rows, columns=["pid", "block", "cond", "mov", "muscle", "mep", "a", "m", "own"])


def preprocess(df):
    n0 = len(df)
    df = df[df.mep >= 0.05].copy()
    grp = df.groupby(["pid", "cond", "mov", "muscle"]).mep
    mu, sd = grp.transform("mean"), grp.transform("std")
    df = df[(df.mep - mu).abs() <= 2 * sd].copy()
    trimmed = 1 - len(df) / n0
    g = df.groupby("pid").mep
    df["z"] = (df.mep - g.transform("mean")) / g.transform("std")
    return df, trimmed


def fit_table2(df):
    x = df.assign(UL=(df.cond == "UL").astype(float), DH=(df.cond == "DH").astype(float),
                  MOV=df.mov.astype(float), FDI=(df.muscle == "FDI").astype(float))
    f = "z ~ (UL + DH) * MOV * FDI"
    x = x[["z", "pid", "UL", "DH", "MOV", "FDI"]]
    res = smf.mixedlm(f, x, groups=x.pid).fit()
    out = {}
    for name in TABLE2:
        out[name] = (float(res.params[name]), float(res.tvalues[name]), float(res.pvalues[name]))
    return out


def fit_pairs(df):
    x = df.assign(cell=np.array([f"{a}_{b}_{c}" for a, b, c in zip(df.muscle, df.cond, df.mov)], dtype=object))
    x = pd.DataFrame({"z": x.z.values, "pid": x.pid.values, "cell": pd.Series(x.cell.values, dtype=object)})
    res = smf.mixedlm("z ~ 0 + C(cell)", x, groups=x.pid).fit()
    names = list(res.fe_params.index)
    out = []
    for p in PAIRS:
        mus, kind, a, b, _ = p
        L = np.zeros(len(names))
        if kind == "mov":
            plus, minus = [f"{mus}_{a}_1"], [f"{mus}_{a}_0"]
        else:
            mv = "1" if kind == "dy" else "0"
            plus, minus = [f"{mus}_{a}_{mv}"], [f"{mus}_{b}_{mv}"]
        for c in plus:
            L[names.index(f"C(cell)[{c}]")] += 1
        for c in minus:
            L[names.index(f"C(cell)[{c}]")] -= 1
        t = res.t_test(L[None, :])
        out.append((float(np.asarray(t.effect).ravel()[0]), float(np.asarray(t.tvalue).ravel()[0]),
                    float(np.asarray(t.pvalue).ravel()[0])))
    return out


def ratio_contrasts(df):
    f = df[df.muscle == "FDI"]
    cells = np.array([[f[(f.pid == p) & (f.cond == COND[b]) & (f.mov == m)].z.mean() for b, m in CELLS]
                      for p in sorted(f.pid.unique())])
    gm = cells.mean(0)
    c, R = contrast_values(gm)
    pc, pR = contrast_values(np.array([paper_fdi(b, m) for b, m in CELLS]))
    sc = (gm - gm[4:].mean()) / R
    return c.tolist(), pc.tolist(), sc.tolist(), int((np.abs(c - pc) <= 0.15).sum())


def mediation(df, rng, n_boot=1000):
    f = df[df.muscle == "FDI"]
    blk = f.groupby(["pid", "cond"]).agg(own=("own", "mean"), mep=("z", "mean")).reset_index()
    own = {c: blk[blk.cond == c].own.values for c in COND}
    order_tests = {}
    from scipy.stats import ttest_rel
    for x, y in (("FB", "UL"), ("FB", "DH"), ("UL", "DH")):
        t = ttest_rel(blk[blk.cond == x].sort_values("pid").own.values, blk[blk.cond == y].sort_values("pid").own.values)
        order_tests[f"{x} - {y}"] = (float(np.mean(own[x]) - np.mean(own[y])), float(t.statistic), float(t.pvalue))

    def paths(b):
        X = b.assign(UL=(b.cond == "UL").astype(float), DH=(b.cond == "DH").astype(float))
        A = np.linalg.lstsq(np.c_[np.ones(len(X)), X.UL, X.DH], X.own, rcond=None)[0]
        B = np.linalg.lstsq(np.c_[np.ones(len(X)), X.UL, X.DH, X.own], X.mep, rcond=None)[0]
        C = np.linalg.lstsq(np.c_[np.ones(len(X)), X.UL, X.DH], X.mep, rcond=None)[0]
        return dict(a_DH=A[2], b_own=B[3], direct_DH=B[2], total_DH=C[2], indirect_DH=A[2] * B[3])
    est = paths(blk)
    pids = blk.pid.unique()
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(pids, len(pids), replace=True)
        bb = pd.concat([blk[blk.pid == p].assign(pid=i) for i, p in enumerate(pick)])
        boots.append(paths(bb))
    ci = {k: (float(np.percentile([b[k] for b in boots], 2.5)), float(np.percentile([b[k] for b in boots], 97.5)))
          for k in est}
    corr = float(np.corrcoef(blk.own, blk.mep)[0, 1])
    return dict(est={k: float(v) for k, v in est.items()}, ci=ci, own_mean={c: float(np.mean(v)) for c, v in own.items()},
                order_tests=order_tests, own_mep_corr=corr)


def run(variant, hyp, g, cv, s, reps, seed0=0, do_mediation=True, verbose=True, noise=None):
    d = load_data()
    P = np.load(os.path.join(OUT, f"participants_{variant}.npz"), allow_pickle=True)
    allr = []
    for rep in range(reps):
        rng = np.random.default_rng(seed0 + rep)
        df, trimmed = preprocess(session(P, d, hyp, g, cv, s, rng, noise=noise))
        t2 = fit_table2(df)
        pr = fit_pairs(df)
        rc, pc, sc, npass = ratio_contrasts(df)
        r = dict(trimmed=trimmed, table2=t2, pairs=pr, ratio=rc, ratio_paper=pc, scaled_cells=sc, ratio_pass=npass)
        r["t2_match"] = int(sum((v[2] < .05) == TABLE2[k][1] and (not TABLE2[k][1] or np.sign(v[0]) == TABLE2[k][0])
                                for k, v in t2.items()))
        r["pair_match"] = int(sum(((p[2] < .05) and np.sign(p[0]) == e[4]) or ((p[2] >= .05) and e[4] == 0)
                                  for p, e in zip(pr, PAIRS)))
        if do_mediation and rep == 0:
            r["mediation"] = mediation(df, rng)
        allr.append(r)
        if verbose:
            print(f"  rep {rep}: trimmed {trimmed:.3%}, Table 2 match {r['t2_match']}/11, pairwise match {r['pair_match']}/18, "
                  f"ratio contrasts {npass}/10", flush=True)
    return allr


def summarise(allr):
    S = {}
    S["t2_match_mean"] = float(np.mean([r["t2_match"] for r in allr]))
    S["pair_match_mean"] = float(np.mean([r["pair_match"] for r in allr]))
    S["ratio_pass_mean"] = float(np.mean([r["ratio_pass"] for r in allr]))
    S["trimmed_mean"] = float(np.mean([r["trimmed"] for r in allr]))
    S["t2"] = {k: dict(coef=float(np.mean([r["table2"][k][0] for r in allr])), z=float(np.mean([r["table2"][k][1] for r in allr])),
                       p_sig=float(np.mean([r["table2"][k][2] < .05 for r in allr])), paper_sign=TABLE2[k][0], paper_sig=TABLE2[k][1])
               for k in TABLE2}
    S["pairs"] = [dict(name=pair_name(p), paper=p[4], diff=float(np.mean([r["pairs"][i][0] for r in allr])),
                       z=float(np.mean([r["pairs"][i][1] for r in allr])),
                       p_sig_pos=float(np.mean([(r["pairs"][i][2] < .05) and r["pairs"][i][0] > 0 for r in allr])),
                       p_sig_neg=float(np.mean([(r["pairs"][i][2] < .05) and r["pairs"][i][0] < 0 for r in allr])),
                       p_match=float(np.mean([((r["pairs"][i][2] < .05) and np.sign(r["pairs"][i][0]) == p[4]) or
                                              ((r["pairs"][i][2] >= .05) and p[4] == 0) for r in allr])))
                  for i, p in enumerate(PAIRS)]
    S["ratio"] = np.mean([r["ratio"] for r in allr], 0).tolist()
    S["ratio_paper"] = allr[0]["ratio_paper"]
    S["scaled_cells"] = np.mean([r["scaled_cells"] for r in allr], 0).tolist()
    if "mediation" in allr[0]:
        S["mediation"] = allr[0]["mediation"]
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="v1")
    ap.add_argument("--hyp", default="gated")
    ap.add_argument("--g", type=float, default=0.30)
    ap.add_argument("--cv", type=float, default=0.35)
    ap.add_argument("--s", type=float, default=0.0)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    tag = a.tag or f"{a.variant}_{a.hyp}_g{a.g}_cv{a.cv}_s{a.s}"
    print(f"=== {tag} ===", flush=True)
    S = summarise(run(a.variant, a.hyp, a.g, a.cv, a.s, a.reps))
    S["config"] = vars(a)
    with open(os.path.join(OUT, f"e3_{tag}.json"), "w") as f:
        json.dump(S, f, indent=1)
    print(f"mean over {a.reps} sessions: Table 2 match {S['t2_match_mean']:.2f}/11 | pairwise {S['pair_match_mean']:.2f}/18 | "
          f"ratio contrasts {S['ratio_pass_mean']:.2f}/10 | trimmed {S['trimmed_mean']:.2%}")
    for k, v in S["t2"].items():
        print(f"  T2 {k:<11} coef {v['coef']:7.3f} z {v['z']:7.2f}  P(p<.05) {v['p_sig']:.2f}   paper: sign {v['paper_sign']:+d} sig {v['paper_sig']}")
    for p in S["pairs"]:
        print(f"  {p['name']:<28} diff {p['diff']:6.3f} z {p['z']:6.2f}  P(match paper {p['paper']:+d}) {p['p_match']:.2f}")
    print("  scaled FDI cells: " + " ".join(f"{v:.2f}" for v in S["scaled_cells"]))
    if "mediation" in S:
        M = S["mediation"]
        print(f"  ownership proxy FB/UL/DH: " + " ".join(f"{M['own_mean'][c]:.2f}" for c in COND) + f"; tests {M['order_tests']}")
        print(f"  mediation est {M['est']}\n  CI {M['ci']}")


if __name__ == "__main__":
    main()
