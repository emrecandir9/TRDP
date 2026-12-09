"""Noise calibration, step 1: measure the MEP noise structure in the paper's own trials (public OSF deposit,
osf.io/473wg; MEPs_amplitude.csv, 32 participants, one row per MEP, before the paper's exclusions).

Model per muscle, on ln(mV), all trials (the < 50 uV and +-2 SD exclusions are applied later, as in the paper):
    ln MEP = cond x movement fixed effects + u_p + w_p * moving + v_(p, block) + e
    u_p    participant baseline                    (the session's gain_p; assumed logN sd 0.30)
    w_p    participant movement-effect deviation   (absent from the session)
    v_pb   block (display) offset, static and moving alike, e.g. coil drift between blocks (absent)
    e      trial noise                             (assumed logN sd 0.35, both muscles, independent)
Fitted with statsmodels MixedLM (REML): groups = participant, random intercept + movement slope, variance
component for block. Cross-muscle correlations: participant (BLUP of u_p) and block (BLUP of v_pb). Trial-level
correlation cannot be identified: the two muscles' artefact exclusions differ in 52 % of cells, so rows do
not pair pulse by pulse; it is reported only for the cells with equal counts, as an upper-bound sketch.
Also: residual shape (skew, excess kurtosis, Student-t df), exclusion rates, and the human effect sizes.

    python3 replication_index/calibrate_noise.py
"""
import json, os, warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
# The unchanged OSF deposit (osf.io/473wg), in data/human/ as for analysis/human_target.py; override with
# TRDP_OSF_DEPOSIT (path of MEPs_amplitude.csv). Embodiment_Quesionnaire.csv is read from the same folder.
DEPOSIT = os.environ.get("TRDP_OSF_DEPOSIT", os.path.abspath(
    os.path.join(HERE, *[".."] * 4, "data", "human", "MEPs_amplitude.csv")))
OUT = os.path.join(HERE, "out")
COND = {"Full Body": "FB", "Upper Limb": "UL", "Hand Detached": "DH"}


def load():
    d = pd.read_csv(DEPOSIT)
    d = pd.DataFrame(dict(pid=d.ID, cond=d.Condition.map(COND), mov=d.Type.astype(int), muscle=d.Muscle,
                          mv=d["Amplitude (millivolt)"].astype(float)))
    d["cond"], d["muscle"] = d.cond.astype(object), d.muscle.astype(object)   # patsy cannot read StringDtype
    d["y"] = np.log(d.mv)
    d["pos"] = d.groupby(["pid", "cond", "mov", "muscle"]).cumcount()
    return d


def fit_muscle(x):
    x = x.assign(block=(x.pid.astype(str) + "_" + x.cond).astype(object))
    m = smf.mixedlm("y ~ C(cond, Treatment('FB')) * mov", x, groups=x.pid, re_formula="1 + mov",
                    vc_formula={"block": "0 + C(cond)"}).fit(reml=True, method=["lbfgs", "powell"])
    cov = m.cov_re.values
    fe = m.fe_params
    k = lambda s: [n for n in fe.index if s in n]
    eff = {"FB": fe["mov"]}
    for c in ("UL", "DH"):
        eff[c] = fe["mov"] + fe[[n for n in k(f"[T.{c}]:mov")][0]]
    base = {"FB": fe["Intercept"]}
    for c in ("UL", "DH"):
        base[c] = fe["Intercept"] + fe[[n for n in k(f"[T.{c}]") if ":mov" not in n][0]]
    # BLUPs of the participant and block effects (for cross-muscle correlations)
    re = m.random_effects
    u = {p: float(v.iloc[0]) for p, v in re.items()}
    blk = {}
    for p, v in re.items():
        for name, val in v.items():
            if name.startswith("block"):
                blk[(p, name.split("[")[-1].rstrip("]"))] = float(val)
    resid = x.y - m.fittedvalues
    return dict(model=m, sd_part=float(np.sqrt(cov[0, 0])), sd_slope=float(np.sqrt(cov[1, 1])),
                r_part_slope=float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])),
                sd_block=float(np.sqrt(m.vcomp[0])), sd_trial=float(np.sqrt(m.scale)),
                log_mov_effect={c: float(v) for c, v in eff.items()},
                log_mov_effect_se=float(m.bse["mov"]),
                static_mV={c: float(np.exp(v)) for c, v in base.items()}, u=u, blk=blk, resid=resid)


def shape(resid, sd):
    z = (resid / sd).values
    df_t, _, _ = stats.t.fit(z, floc=0)
    return dict(skew=float(stats.skew(z)), excess_kurtosis=float(stats.kurtosis(z)), t_df=float(df_t),
                frac_beyond_3sd=float((np.abs(z) > 3).mean()), normal_expect_beyond_3sd=0.0027)


def exclusions(d):
    lo = d.mv < 0.05
    x = d[~lo]
    g = x.groupby(["pid", "cond", "mov", "muscle"]).mv
    out = (x.mv - g.transform("mean")).abs() > 2 * g.transform("std")
    return dict(below_50uV=float(lo.mean()), beyond_2sd=float(out.sum() / len(d)),
                total=float((lo.sum() + out.sum()) / len(d)),
                below_50uV_by_muscle={m: float((d[d.muscle == m].mv < 0.05).mean()) for m in ("FDI", "ADM")},
                design_rows=32 * 3 * 2 * 30 * 2, deposited_rows=int(len(d)))


def main():
    d = load()
    res = {m: fit_muscle(d[d.muscle == m]) for m in ("FDI", "ADM")}
    F, A = res["FDI"], res["ADM"]
    pids = sorted(F["u"])
    r_part = float(np.corrcoef([F["u"][p] for p in pids], [A["u"][p] for p in pids])[0, 1])
    keys = sorted(set(F["blk"]) & set(A["blk"]))
    r_block = float(np.corrcoef([F["blk"][k] for k in keys], [A["blk"][k] for k in keys])[0, 1])
    # trial-level, equal-count cells only (rows assumed aligned within such a cell; not guaranteed)
    dd = d.assign(res=pd.concat([F["resid"], A["resid"]]))
    cnt = dd.groupby(["pid", "cond", "mov", "muscle"]).size().unstack("muscle")
    eq = cnt[cnt.FDI == cnt.ADM].index
    w = dd.set_index(["pid", "cond", "mov"]).loc[eq].reset_index()
    w = w.pivot_table(index=["pid", "cond", "mov", "pos"], columns="muscle", values="res").dropna()
    r_trial = float(np.corrcoef(w.FDI, w.ADM)[0, 1])
    out = {}
    for m, r in res.items():
        out[m] = {k: v for k, v in r.items() if k not in ("model", "u", "blk", "resid")}
        out[m]["shape"] = shape(r["resid"], r["sd_trial"])
    out["cross_muscle"] = dict(r_participant=r_part, r_block=r_block, r_trial_equal_count_cells=r_trial,
                               n_trial_pairs=int(len(w)), note="r_trial is a sketch: pulse pairing not guaranteed")
    out["exclusions"] = exclusions(d)
    out["assumed_before"] = dict(sd_part=0.30, sd_slope=0.0, sd_block=0.0, sd_trial=0.35, r_part=1.0, r_block=0.0,
                                 r_trial=0.0, FDI_mV=1.5, ADM_mV=0.75, g=0.30)
    out["source"] = "osf.io/473wg MEPs_amplitude.csv"
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "noise_human.json"), "w"), indent=1)
    for m in ("FDI", "ADM"):
        o = out[m]
        print(f"{m}: static mV " + " ".join(f"{c}={v:.2f}" for c, v in o["static_mV"].items())
              + f" | sd part {o['sd_part']:.3f} slope {o['sd_slope']:.3f} (r {o['r_part_slope']:+.2f}) block {o['sd_block']:.3f} trial {o['sd_trial']:.3f}"
              + " | ln mov effect " + " ".join(f"{c}={v:+.3f}" for c, v in o["log_mov_effect"].items())
              + f" (se {o['log_mov_effect_se']:.3f}) | skew {o['shape']['skew']:+.2f} kurt {o['shape']['excess_kurtosis']:+.2f} t-df {o['shape']['t_df']:.1f}")
    print("cross-muscle:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out["cross_muscle"].items()})
    print("exclusions:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out["exclusions"].items()})


if __name__ == "__main__":
    main()
