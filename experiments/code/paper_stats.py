"""Compare virtual-participant MEP proxies with the base paper (Matamala-Gomez et al., Sci Rep 2025, 15:13364).

Paper side (FDI muscle). The six cell values are rebuilt from the fixed-effect coefficients in the paper's
Table 2 (reference level: Full Body, static, ADM). Then, exactly as in the paper, every participant's MEPs are
z-normalised within participant (subtract the participant mean, divide by the participant SD).

Because the model has no trial noise and N is ours to choose, p-values are meaningless here. The comparison
is therefore on RELATIVE effect sizes: each contrast is divided by the range
    R = mean(attached moving cells) - mean(detached-hand cells)
so that the unit of the model (z of a noise-free model) and the unit of the paper (z of noisy human MEPs) drop out.
A contrast PASSES when the model value is within +-TOL of the paper value (TOL = 0.15 of R, our choice).

Usage:
    python paper_stats.py --participants participants.npz [--target ../TRDP_dataset/latent_representations/snn/condition_rdm_target.npy]
"""
import argparse
import numpy as np
from scipy.stats import spearmanr

TOL = 0.15

# Table 2 coefficients (Matamala-Gomez et al. 2025). Reference: Full Body, static, ADM.
C = dict(UL=-0.004, DH=-0.047, MOV=0.018, FDI=0.680, UL_MOV=0.075, DH_MOV=-0.007, UL_FDI=-0.007, DH_FDI=-0.157,
         MOV_FDI=0.183, UL_MOV_FDI=-0.094, DH_MOV_FDI=-0.197)


def paper_fdi(body, mov):
    ul, dh, m = body == 1, body == 2, mov == 1
    v = C["FDI"]
    v += C["UL"] * ul + C["DH"] * dh + C["MOV"] * m
    v += C["UL_MOV"] * (ul and m) + C["DH_MOV"] * (dh and m)
    v += C["UL_FDI"] * ul + C["DH_FDI"] * dh + C["MOV_FDI"] * m
    v += C["UL_MOV_FDI"] * (ul and m) + C["DH_MOV_FDI"] * (dh and m)
    return v


CELLS = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]
NAMES = ["FB-st", "FB-dy", "UL-st", "UL-dy", "DH-st", "DH-dy"]
CONTRASTS = [  # name, (cells added), (cells subtracted)  -> cell indices into CELLS
    ("movement effect, full body", [1], [0]),
    ("movement effect, upper limb", [3], [2]),
    ("movement effect, detached hand", [5], [4]),
    ("static: full body - detached", [0], [4]),
    ("static: upper limb - detached", [2], [4]),
    ("moving: full body - detached", [1], [5]),
    ("moving: upper limb - detached", [3], [5]),
    ("static: full body - upper limb", [0], [2]),
    ("moving: full body - upper limb", [1], [3]),
    ("interaction: movement effect attached - detached", [1, 3], [0, 2, 5, 4]),
]


def contrast_values(cell):
    """cell: array (6,) of cell means. Returns fractions of R for each contrast."""
    R = (cell[1] + cell[3]) / 2 - (cell[4] + cell[5]) / 2
    out = []
    for name, plus, minus in CONTRASTS:
        if name.startswith("interaction"):
            # (mean movement effect in FB and UL) - (movement effect in DH)
            val = ((cell[1] - cell[0]) + (cell[3] - cell[2])) / 2 - (cell[5] - cell[4])
        else:
            val = np.mean(cell[plus]) - np.mean(cell[minus])
        out.append(val / R if R != 0 else np.nan)
    return np.array(out), R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participants", required=True)
    ap.add_argument("--target", default=None)
    a = ap.parse_args()

    P = np.load(a.participants, allow_pickle=True)
    part, body, mov = P["participant"], P["body"], P["movement"]
    hyps = [k[4:] for k in P.files if k.startswith("mep_")]

    paper_cells = np.array([paper_fdi(b, m) for b, m in CELLS])
    paper_c, paper_R = contrast_values(paper_cells)
    scaled = (paper_cells - paper_cells[4:].mean()) / paper_R
    print("PAPER (FDI), rebuilt from Table 2, scaled so detached hand = 0 and attached moving = 1:")
    print("  " + "  ".join(f"{n} {v:5.2f}" for n, v in zip(NAMES, scaled)) + f"   (range R = {paper_R:.3f} z)\n")

    ids = np.unique(part)
    summary = {}
    for h in hyps:
        mep = P["mep_" + h]
        cells = np.full((len(ids), 6), np.nan)
        for j, p in enumerate(ids):
            sel = part == p
            x = mep[sel]
            z = (x - x.mean()) / (x.std() + 1e-12)           # paper: z-normalise within participant
            for c, (b, m) in enumerate(CELLS):
                s2 = (body[sel] == b) & (mov[sel] == m)
                if s2.any():
                    cells[j, c] = z[s2].mean()
        ok = ~np.isnan(cells).any(1)
        cells = cells[ok]
        gm = cells.mean(0)
        per = np.array([contrast_values(c)[0] for c in cells])
        c_group, R = contrast_values(gm)
        sc = (gm - gm[4:].mean()) / R if R else gm * np.nan
        rmse = float(np.sqrt(np.mean((sc - scaled) ** 2)))
        rho = spearmanr(sc, scaled)[0] if np.ptp(sc) > 0 else float("nan")
        print(f"=== hypothesis: {h}  ({ok.sum()} participants, group R = {R:.3f} z) ===")
        print("  scaled cells:  " + "  ".join(f"{n} {v:5.2f}" for n, v in zip(NAMES, sc)) + f"   RMSE vs paper {rmse:.3f}, rank rho {rho:.2f}")
        print(f"  {'contrast (fraction of R)':<50}{'paper':>7}{'model':>8}{'  (sd)':>8}{'sign agrees':>13}  verdict")
        passed = 0
        for i, (name, _, _) in enumerate(CONTRASTS):
            pv, mv = paper_c[i], c_group[i]
            good = abs(mv - pv) <= TOL
            passed += good
            if abs(pv) < 0.1:       # paper effect ~0: agreement = model effect also ~0 in most participants
                agree = np.mean(np.abs(per[:, i]) < TOL)
            else:
                agree = np.mean(np.sign(per[:, i]) == np.sign(pv))
            print(f"  {name:<50}{pv:7.2f}{mv:8.2f}{per[:, i].std():8.2f}{agree:13.0%}  {'PASS' if good else 'fail'}")
        print(f"  -> {passed} of {len(CONTRASTS)} contrasts within +-{TOL} of the paper")
        if a.target:
            T = np.load(a.target)
            iu = np.triu_indices(6, 1)
            M = np.abs(gm[:, None] - gm[None, :])
            print(f"  RDM Spearman rho vs condition_rdm_target.npy (group-mean amplitudes): {spearmanr(M[iu], T[iu])[0]:.3f}")
        print()
        summary[h] = passed
    print("SUMMARY (contrasts passed): " + ", ".join(f"{h} {v}/{len(CONTRASTS)}" for h, v in summary.items()))
    print("Not modelled: ADM control muscle, ownership questionnaires, trial timing, immersion; paper values: FDI only.")


if __name__ == "__main__":
    main()
