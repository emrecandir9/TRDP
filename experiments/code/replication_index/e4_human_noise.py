"""Noise calibration, step 4: is the paper's analysis calibrated under the noise measured in its own trials?

Oracle gated model with the human noise (noise_human.json), g = 0.465 (human FB FDI effect), s = 0. FB and UL get
the same drive and ADM gets none, so these comparisons have a true effect of zero (NULLS); TRUE lists real effects.
Each simulated session (N = 32, paper preprocessing) is tested four ways:
  pooled        the paper: one trial-level mixed model, both muscles, random intercept per participant
  split         the same per muscle
  split_block   per muscle + a variance component for the block (participant x display)
  paired        paired t-test on participant cell means (participant as the unit)
The same four tests are then applied to the paper's own trials (MEPs_amplitude.csv, paper preprocessing).
    python3 replication_index/e4_human_noise.py --reps 200 --jobs 20
"""
import argparse, json, multiprocessing as mp, os, sys, warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import ttest_rel
import common_index as ci
sys.path.insert(0, os.path.join(os.path.dirname(ci.HERE), "replication"))
import e3_session as e3
from calibrate_noise import DEPOSIT, COND

warnings.filterwarnings("ignore")
NULLS = [("FDI", "FB", "UL", 0), ("FDI", "FB", "UL", 1), ("ADM", "FB", "DH", 0), ("ADM", "FB", "DH", 1),
         ("ADM", "UL", "DH", 0), ("ADM", "UL", "DH", 1), ("ADM", "UL", "FB", 0), ("ADM", "UL", "FB", 1)]
TRUE = [("FDI", "FB", "DH", 0), ("FDI", "FB", "DH", 1), ("FDI", "UL", "DH", 1)]
MOVS = [("FDI", "FB"), ("FDI", "UL"), ("FDI", "DH"), ("ADM", "FB"), ("ADM", "UL"), ("ADM", "DH")]
METHODS = ("pooled", "split", "split_block", "paired")
G = {}


def cells(x):
    x = x.copy()
    x["cell"] = [f"{a}_{b}_{c}" for a, b, c in zip(x.muscle, x.cond, x.mov)]
    x["block"] = [f"{p}_{c}" for p, c in zip(x.pid, x.cond)]
    x["cell"], x["block"] = x.cell.astype(object), x.block.astype(object)
    return x


def fit(x, block):
    try:
        if block:
            return smf.mixedlm("z ~ 0 + C(cell)", x, groups=x.pid, vc_formula={"b": "0 + C(block)"}).fit(method=["lbfgs"])
        return smf.mixedlm("z ~ 0 + C(cell)", x, groups=x.pid).fit()
    except Exception:
        return smf.ols("z ~ 0 + C(cell)", x).fit()


def p_of(res, a, b, c=None, d=None):
    names = list(res.fe_params.index) if hasattr(res, "fe_params") else list(res.params.index)
    L = np.zeros((1, len(names)))
    L[0, names.index(f"C(cell)[{a}]")] += 1
    L[0, names.index(f"C(cell)[{b}]")] -= 1
    return float(np.asarray(res.t_test(L).pvalue).ravel()[0])


def tests(df):
    """p-values for every comparison, by method. Display comparisons A - B at a movement; movement effects."""
    x = cells(df)
    res = {"pooled": fit(x, False)}
    for m in ("FDI", "ADM"):
        res[f"split_{m}"] = fit(x[x.muscle == m], False)
        res[f"split_block_{m}"] = fit(x[x.muscle == m], True)
    means = x.groupby(["pid", "muscle", "cond", "mov"]).z.mean()
    out = {k: {} for k in METHODS}
    comps = [(f"{m} {'moving' if v else 'static'}: {a} - {b}", f"{m}_{a}_{v}", f"{m}_{b}_{v}", (m, a, v), (m, b, v))
             for m, a, b, v in NULLS + TRUE]
    comps += [(f"{m} movement effect, {c}", f"{m}_{c}_1", f"{m}_{c}_0", (m, c, 1), (m, c, 0)) for m, c in MOVS]
    for name, A, B, ka, kb in comps:
        mus = A.split("_")[0]
        out["pooled"][name] = p_of(res["pooled"], A, B)
        out["split"][name] = p_of(res[f"split_{mus}"], A, B)
        out["split_block"][name] = p_of(res[f"split_block_{mus}"], A, B)
        xa = means.xs(ka, level=("muscle", "cond", "mov")); xb = means.xs(kb, level=("muscle", "cond", "mov"))
        out["paired"][name] = float(ttest_rel(xa.values, xb.loc[xa.index].values).pvalue)
    return out


def one(rep):
    rng = np.random.default_rng(20000 + rep)
    df, _ = e3.preprocess(e3.session(G["P"], G["d"], "gated", G["g"], 0.0, 0.0, rng, noise=G["N"]))
    return tests(df)


def human():
    d = pd.read_csv(DEPOSIT)
    df = pd.DataFrame(dict(pid=d.ID, block=0, cond=d.Condition.map(COND).astype(object), mov=d.Type.astype(int),
                           muscle=d.Muscle.astype(object), mep=d["Amplitude (millivolt)"].astype(float)))
    df, trimmed = e3.preprocess(df)
    return tests(df), trimmed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=20)
    ap.add_argument("--g", type=float, default=0.465)
    a = ap.parse_args()
    G.update(d=ci.load_data(("dinov2", "clip")), g=a.g,
             P=dict(np.load(os.path.join(ci.OUT, "participants_oracle.npz"), allow_pickle=True)),  # in memory: forks share no file handle
             N=e3.load_noise(os.path.join(ci.OUT, "noise_human.json")))
    H, trimmed = human()
    with mp.get_context("fork").Pool(a.jobs) as pool:
        R = pool.map(one, range(a.reps))
    names = list(R[0]["pooled"])
    rate = {k: {n: float(np.mean([r[k][n] < .05 for r in R])) for n in names} for k in METHODS}
    kind = {n: ("null" if any(n == f"{m} {'moving' if v else 'static'}: {x} - {y}" for m, x, y, v in NULLS) or
                n.startswith("ADM movement") or n == "FDI movement effect, DH" else "true") for n in names}
    out = dict(sim_sig_rate=rate, kind=kind, human_p=H, human_trimmed=trimmed, reps=a.reps, g=a.g)
    json.dump(out, open(os.path.join(ci.OUT, "e4_human_noise.json"), "w"), indent=1)
    print(f"{'comparison':<28}{'kind':<6}" + "".join(f"{m:>12}" for m in METHODS) + "  | human p: " + " ".join(f"{m[:6]:>7}" for m in METHODS))
    for n in names:
        print(f"{n:<28}{kind[n]:<6}" + "".join(f"{rate[m][n]:12.2f}" for m in METHODS) + "  |          " + " ".join(f"{H[m][n]:7.3f}" for m in METHODS))


if __name__ == "__main__":
    main()
