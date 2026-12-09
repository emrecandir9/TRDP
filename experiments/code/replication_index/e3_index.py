"""E3 on the index dataset: the thumb E3 session and analysis code unchanged (replication/e3_session.py),
pointed at this dataset's participants. Same paper targets (Table 2, Fig. 2 / Table 3, ratio contrasts).
    python3 replication_index/e3_index.py --variant v1 --hyp gated --reps 20
    python3 replication_index/e3_index.py --variant v1 --noise human --g 0.465      # noise measured in the paper's trials
--noise human uses out/noise_human.json (calibrate_noise.py); cv is then ignored. --gauss: normal instead of t tails.
"""
import json, os, sys
import common_index as ci
sys.path.insert(0, os.path.join(os.path.dirname(ci.HERE), "replication"))
import e3_session as e3

e3.load_data = lambda: ci.load_data(("dinov2", "clip"))
e3.OUT = ci.OUT
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    for k, v in dict(variant="v1", hyp="gated", tag=None, noise=None).items(): ap.add_argument("--" + k, default=v)
    for k, v in dict(g=0.30, cv=0.35, s=0.0).items(): ap.add_argument("--" + k, type=float, default=v)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--gauss", action="store_true")
    a = ap.parse_args()
    N = None
    if a.noise == "human":
        N = e3.load_noise(os.path.join(ci.OUT, "noise_human.json"), t_tails=not a.gauss)
    tag = a.tag or (f"{a.variant}_{a.hyp}_g{a.g}_cv{a.cv}_s{a.s}" if N is None else
                    f"{a.variant}_{a.hyp}_g{a.g}_human{'G' if a.gauss else ''}_s{a.s}")
    S = e3.summarise(e3.run(a.variant, a.hyp, a.g, a.cv, a.s, a.reps, verbose=False, noise=N))
    S["config"] = vars(a)
    json.dump(S, open(os.path.join(ci.OUT, f"e3_{tag}.json"), "w"), indent=1)
    print(f"{tag}: Table2 {S['t2_match_mean']:.2f}/11 | pairs {S['pair_match_mean']:.2f}/18 | ratio {S['ratio_pass_mean']:.2f}/10 | "
          f"trimmed {S['trimmed_mean']:.2%} | cells " + " ".join(f"{v:.2f}" for v in S["scaled_cells"]), flush=True)
