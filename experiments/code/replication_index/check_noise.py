"""Noise calibration, step 2: recovery check. Simulate sessions with the measured noise (v1 gated, g calibrated),
refit calibrate_noise's model to the simulated MEPs, and compare with the human values; also exclusion rates.
    python3 replication_index/check_noise.py --reps 3
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
import common_index as ci
sys.path.insert(0, os.path.join(os.path.dirname(ci.HERE), "replication"))
import e3_session as e3
from calibrate_noise import fit_muscle, shape

KEYS = ["sd_part", "sd_slope", "sd_block", "sd_trial"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--g", type=float, default=0.465)
    a = ap.parse_args()
    d = ci.load_data(("dinov2",))
    P = np.load(os.path.join(ci.OUT, "participants_v1.npz"), allow_pickle=True)
    H = json.load(open(os.path.join(ci.OUT, "noise_human.json")))
    N = e3.load_noise(os.path.join(ci.OUT, "noise_human.json"))
    rec = []
    for rep in range(a.reps):
        df = e3.session(P, d, "gated", a.g, 0.0, 0.0, np.random.default_rng(500 + rep), noise=N)
        _, trimmed = e3.preprocess(df.copy())
        x = pd.DataFrame(dict(pid=df.pid, cond=df.cond.astype(object), mov=df.mov.astype(int),
                              muscle=df.muscle.astype(object), mv=df.mep, y=np.log(df.mep)))
        r = {"trimmed": trimmed}
        for m in ("FDI", "ADM"):
            f = fit_muscle(x[x.muscle == m])
            r[m] = {k: f[k] for k in KEYS}
            r[m]["mov"] = f["log_mov_effect"]
            r[m]["kurt"] = shape(f["resid"], f["sd_trial"])["excess_kurtosis"]
        rec.append(r)
        print(f"rep {rep}: trimmed {trimmed:.2%} | " + " | ".join(
            f"{m} " + " ".join(f"{k[3:]} {r[m][k]:.3f}" for k in KEYS) + f" kurt {r[m]['kurt']:+.2f} mov "
            + " ".join(f"{c} {v:+.3f}" for c, v in r[m]["mov"].items()) for m in ("FDI", "ADM")), flush=True)
    print(f"human:  trimmed {H['exclusions']['total']:.2%} | " + " | ".join(
        f"{m} " + " ".join(f"{k[3:]} {H[m][k]:.3f}" for k in KEYS) + f" kurt {H[m]['shape']['excess_kurtosis']:+.2f} mov "
        + " ".join(f"{c} {v:+.3f}" for c, v in H[m]["log_mov_effect"].items()) for m in ("FDI", "ADM")))
    json.dump(rec, open(os.path.join(ci.OUT, "noise_recovery.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
