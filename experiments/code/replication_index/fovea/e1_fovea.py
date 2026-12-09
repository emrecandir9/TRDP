"""Foveated E1 (DESIGN.md, measure 1): attachment layer per variant, 20 leave-one-source-out folds x 2 seeds.
Reports held-out AUC on the paper displays, mean a per display and the matched differences of a.
    python3 replication_index/fovea/e1_fovea.py --jobs 20
"""
import argparse, json, multiprocessing as mp, os
import numpy as np
from common_fovea import load_all, encode_blocks, VARIANTS, ci
from common_index import split, train_layer, evidence, auc, SHORT

D = {}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def run(job):
    variant, src, seed = job
    d = D["d"]
    train, test = split(d, src)
    steps = encode_blocks(d, variant, train)
    win = train_layer(steps, train, 300, seed=1000 * seed + src)
    s = evidence(win, d["attached"], train, 300)
    pm = d["paper"][test]
    cond = {SHORT[c]: float(s[test][d["body"][test] == c].mean()) for c in range(10)}
    return dict(variant=variant, src=int(src), seed=seed, train_auc=auc(s[train], d["attached"][train]),
                test_auc=auc(s[test][pm], d["attached"][test][pm]), cond=cond)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=20); ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    D["d"] = load_all()
    os.makedirs(OUT, exist_ok=True)
    jobs = [(v, s, k) for v in VARIANTS for s in range(1, 21) for k in range(a.seeds)]
    with mp.get_context("fork").Pool(a.jobs) as p:
        res = p.map(run, jobs)
    json.dump(res, open(os.path.join(OUT, "e1_fovea.json"), "w"))
    print(f"{'variant':<9}{'trAUC':>7}{'teAUC':>7} | " + " ".join(f"{s:>7}" for s in SHORT[:10]) + " | stub-gap arm-hand")
    for v in VARIANTS:
        R = [r for r in res if r["variant"] == v]
        cm = {s: np.mean([r["cond"][s] for r in R]) for s in SHORT[:10]}
        print(f"{v:<9}{np.mean([r['train_auc'] for r in R]):7.3f}{np.mean([r['test_auc'] for r in R]):7.3f} | "
              + " ".join(f"{cm[s]:7.2f}" for s in SHORT[:10]) + f" | {cm['stub'] - cm['gapstub']:+.2f}   {cm['armwin'] - cm['handwin']:+.2f}")


if __name__ == "__main__":
    main()
