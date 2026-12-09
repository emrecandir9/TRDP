import json, os, numpy as np
from common_index import OUT, SHORT
res = json.load(open(os.path.join(OUT, "e1_index.json")))
g = {}
for r in res: g.setdefault((r["layer"], r["enc"], r["n_pc"], r["whiten"], r["n_exc"]), []).append(r)
print(f"{'layer':<6}{'enc':<10}{'PC':>4}{'wh':>3} {'trAUC':>6} {'teAUC':>6} | " + " ".join(f"{s:>7}" for s in SHORT) + " | stub-gap arm-hand")
for k in sorted(g, key=str):
    G = g[k]
    cm = {s: np.mean([r["cond"][s] for r in G]) for s in SHORT}
    sg = [r["cond"]["stub"] - r["cond"]["gapstub"] for r in G]; ah = [r["cond"]["armwin"] - r["cond"]["handwin"] for r in G]
    print(f"{k[0]:<6}{k[1]:<10}{k[2]:>4}{int(k[3]):>3} {np.mean([r['train_auc'] for r in G]):6.3f} {np.mean([r['test_auc'] for r in G]):6.3f} | "
          + " ".join(f"{cm[s]:7.2f}" for s in SHORT) + f" | {np.mean(sg):+.2f} ({np.mean(np.array(sg)>0):.2f}) {np.mean(ah):+.2f} ({np.mean(np.array(ah)>0):.2f})")
    if k[0] == "diff":
        print("        movement AUC by display: " + " ".join(f"{SHORT[int(c)]}={np.mean([r['mov_auc'][c] for r in G]):.2f}" for c in G[0]["mov_auc"]))
