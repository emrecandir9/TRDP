"""Noise calibration, step 5: like-for-like scoring. The 18 Fig. 2 / Table 3 comparisons are tested the same way
in the human trials and in each simulated session: paired t-test on participant cell means (z-normalised, paper
preprocessing), the test e4_human_noise.py found calibrated under the human noise. Target = the human verdict
under that test (sign if p < .05, else 0), not the paper's pooled-model verdict.
    python3 replication_index/score_paired.py --reps 50 --jobs 20
"""
import argparse, json, multiprocessing as mp, os, sys, warnings
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
import common_index as ci
sys.path.insert(0, os.path.join(os.path.dirname(ci.HERE), "replication"))
import e3_session as e3
from calibrate_noise import DEPOSIT, COND

warnings.filterwarnings("ignore")
RUNS = [("oracle", "gated", 0.465, 0.0), ("v1", "gated", 0.465, 0.0), ("v1", "gated", 0.465, 0.4),
        ("v1_clip", "gated", 0.465, 0.0), ("v1_low", "gated", 0.465, 0.0), ("rule", "gated", 0.465, 0.0),
        ("v1_rand", "gated", 0.465, 0.0), ("v0", "gated", 0.465, 0.0), ("v1", "additive", 0.465, 0.0),
        ("v1", "embodiment", 0.465, 0.0), ("v1", "resonance", 0.465, 0.0), ("v1_shuf", "gated", 0.465, 0.0),
        ("v1", "gated", 0.3, 0.0),
        # post hoc: strict gate (drive 2 a m), g calibrated the same way (human FB FDI movement effect)
        ("v1", "strict_gated", 0.197, 0.0), ("oracle", "strict_gated", 0.197, 0.0), ("v1_low", "strict_gated", 0.197, 0.0),
        ("v1_rand", "strict_gated", 0.197, 0.0)]
G = {}


def verdicts(df):
    means = df.groupby(["pid", "muscle", "cond", "mov"]).z.mean()
    out = []
    for mus, kind, a, b, _ in e3.PAIRS:
        if kind == "mov":
            ka, kb = (mus, a, 1), (mus, a, 0)
        else:
            v = 1 if kind == "dy" else 0
            ka, kb = (mus, a, v), (mus, b, v)
        xa = means.xs(ka, level=("muscle", "cond", "mov")); xb = means.xs(kb, level=("muscle", "cond", "mov"))
        diff = xa.values - xb.loc[xa.index].values
        p = ttest_rel(xa.values, xb.loc[xa.index].values).pvalue
        out.append((float(diff.mean()), float(p), int(np.sign(diff.mean())) if p < .05 else 0))
    return out


def human():
    d = pd.read_csv(DEPOSIT)
    df = pd.DataFrame(dict(pid=d.ID, block=0, cond=d.Condition.map(COND).astype(object), mov=d.Type.astype(int),
                           muscle=d.Muscle.astype(object), mep=d["Amplitude (millivolt)"].astype(float)))
    return verdicts(e3.preprocess(df)[0])


def one(job):
    (variant, hyp, g, s), rep = job
    rng = np.random.default_rng(30000 + rep)
    df, _ = e3.preprocess(e3.session(G[variant], G["d"], hyp, g, 0.0, s, rng, noise=G["N"]))
    return job[0], [v[2] for v in verdicts(df)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--jobs", type=int, default=20)
    a = ap.parse_args()
    G["d"] = ci.load_data(("dinov2", "clip"))
    G["N"] = e3.load_noise(os.path.join(ci.OUT, "noise_human.json"))
    for v in {r[0] for r in RUNS}:
        G[v] = dict(np.load(os.path.join(ci.OUT, f"participants_{v}.npz"), allow_pickle=True))
    H = human()
    target = [h[2] for h in H]
    paper = [p[4] for p in e3.PAIRS]
    with mp.get_context("fork").Pool(a.jobs) as pool:
        R = pool.map(one, [(r, k) for r in RUNS for k in range(a.reps)])
    res = {}
    for r in RUNS:
        V = np.array([v for job, v in R if job == r])
        key = f"{r[0]}_{r[1]}_g{r[2]}_s{r[3]}"
        res[key] = dict(match_human_paired=float((V == target).sum(1).mean()),
                        match_paper=float((V == paper).sum(1).mean()),
                        per_pair=(V == target).mean(0).tolist())
    names = [e3.pair_name(p) for p in e3.PAIRS]
    out = dict(names=names, paper_verdict=paper, human_paired=[dict(diff=h[0], p=h[1], verdict=h[2]) for h in H],
               runs=res, reps=a.reps)
    json.dump(out, open(os.path.join(ci.OUT, "score_paired.json"), "w"), indent=1)
    print(f"{'comparison':<28}{'paper':>6}{'human paired':>14}")
    for n, p, h in zip(names, paper, H):
        print(f"{n:<28}{p:>6}{h[2]:>6}  (p {h[1]:.3f})")
    print(f"human paired verdicts agree with paper on {sum(int(p == h[2]) for p, h in zip(paper, H))}/18")
    for k, v in res.items():
        print(f"{k:<32} match human-paired {v['match_human_paired']:.2f}/18 | match paper (paired test) {v['match_paper']:.2f}/18")


if __name__ == "__main__":
    main()
