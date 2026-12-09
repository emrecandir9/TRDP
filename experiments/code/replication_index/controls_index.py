"""Noise-free gated-circuit predictions on every display, including Emre's controls (never trained on).
Delta(x) = mean r(a(1+m))/r(2) over moving frames - over static frames of display x, per participant; 32 participants.
Matched pairs (Emre spec S3(a)): stub - gap stub, arm window - hand window (connected member should be larger)."""
import os, json, numpy as np
from common_index import load_data, simulate, make_pool, OUT, SHORT
TH, _ = make_pool(12); R2 = simulate(np.array([2.0]), TH)[0]
d = load_data(("dinov2",))
res = {}
for v in ["v1", "v1_clip", "v1_low", "v1_rand", "v0", "rule"]:
    P = np.load(os.path.join(OUT, f"participants_{v}.npz"), allow_pickle=True)
    D = np.zeros((len(P["participant"]), 11))
    for i in range(len(P["participant"])):
        t, a, m = P["test"][i], P["a"][i], P["m"][i]
        r = simulate(np.clip(a * (1 + m), 0, 2), TH) / R2
        for c in range(11):
            b = d["body"][t] == c
            D[i, c] = r[b & (d["mov"][t] == 1)].mean() - r[b & (d["mov"][t] == 0)].mean()
    sg, ah = D[:, 4] - D[:, 5], D[:, 6] - D[:, 7]
    res[v] = dict(delta={s: float(D[:, j].mean()) for j, s in enumerate(SHORT)},
                  stub_minus_gap=float(sg.mean()), stub_frac_pos=float((sg > 0).mean()),
                  arm_minus_hand=float(ah.mean()), arm_frac_pos=float((ah > 0).mean()),
                  C=float(((D[:, 0] + D[:, 1]) / 2 - D[:, 2]).mean()), DH_over_FB=float(D[:, 2].mean() / D[:, 0].mean()),
                  UL_over_FB=float(D[:, 1].mean() / D[:, 0].mean()))
    print(f"{v:<8} " + " ".join(f"{s}={D[:, j].mean():.2f}" for j, s in enumerate(SHORT)) +
          f" | stub-gap {sg.mean():+.2f} ({(sg>0).mean():.0%}) arm-hand {ah.mean():+.2f} ({(ah>0).mean():.0%}) | DH/FB {res[v]['DH_over_FB']:.2f} UL/FB {res[v]['UL_over_FB']:.2f}")
json.dump(res, open(os.path.join(OUT, "controls_index.json"), "w"), indent=1)
