"""Figures for report.md. Reads the saved index and thumb outputs; Emre's numbers are copied from
TRDP_latest/docs/evaluation/controls_all_models_exploratory.md (commit 9468224).
    python3 figures.py
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SNN = os.path.join(os.path.dirname(HERE), "code")
IDX, THB = f"{SNN}/replication_index/out", f"{SNN}/replication/out"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def e3(d, tag):
    return json.load(open(f"{d}/e3_{tag}_g0.3_cv0.35_s0.0.json"))


def fig_paper():
    rows = [("v1 · gated", "v1_gated"), ("v1 · graded-half", "v1_graded_half"), ("oracle · gated", "oracle_gated"),
            ("v1_rand · gated", "v1_rand_gated"), ("v1 · additive", "v1_additive"), ("v1 · embodiment", "v1_embodiment"),
            ("v0 · gated", "v0_gated"), ("v1 · resonance", "v1_resonance"), ("v1_shuf · gated (null)", "v1_shuf_gated")]
    th = [e3(THB, t)["ratio_pass_mean"] for _, t in rows]
    ix = [e3(IDX, t)["ratio_pass_mean"] for _, t in rows]
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    h = 0.36
    ax.barh(y + h / 2, th, h - 0.04, color=BLUE, label="Thumb (17 Nov)")
    ax.barh(y - h / 2, ix, h - 0.04, color=ORANGE, label="Index (19 Nov)")
    for yy, a, b in zip(y, th, ix):
        ax.text(a + 0.1, yy + h / 2, f"{a:.1f}", va="center", fontsize=7.5, color=INK2)
        ax.text(b + 0.1, yy - h / 2, f"{b:.1f}", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y, [r for r, _ in rows])
    ax.set_xlim(0, 10.8)
    ax.set_xlabel("Paper ratio contrasts matched (of 10), mean of 20 sessions")
    ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{HERE}/fig1_paper_targets.png", dpi=200); plt.close(fig)


def fig_controls():
    emre = [("H2 (forearm gate), OpenCLIP", (1.36, 1.18, 1.55), (0.35, 0.26, 0.44)),
            ("H2 (forearm gate), DINOv2", (0.03, -0.04, 0.12), (0.68, 0.47, 0.91)),
            ("Ungated, OpenCLIP", (0.55, 0.44, 0.65), (-0.03, -0.08, 0.02)),
            ("H2-learned, OpenCLIP", (-0.05, -0.14, 0.04), (0.04, -0.05, 0.13)),
            ("Visible-area gate, OpenCLIP", (-0.05, -0.13, 0.02), (0.00, -0.08, 0.09))]
    C = json.load(open(f"{IDX}/emre_criteria_index.json"))
    names = [("rule (his forearm value)", "rule"), ("v1 (DINOv2)", "v1"), ("v1_clip", "v1_clip"),
             ("v1_low (4 statistics)", "v1_low"), ("v1_rand", "v1_rand")]
    mine = [(n, (C[k]["point"]["stub_gap"], *C[k]["ci"]["stub_gap"]), (C[k]["point"]["arm_hand"], *C[k]["ci"]["arm_hand"]))
            for n, k in names]
    fig, axs = plt.subplots(2, 2, figsize=(6.6, 4.2), sharey="row")
    for r, (rows, col, unit) in enumerate([(emre, BLUE, "spikes"), (mine, ORANGE, "normalised rate")]):
        for c, title in enumerate(["Stub − gap stub", "Arm window − hand window"]):
            ax = axs[r, c]
            y = np.arange(len(rows))[::-1]
            for yy, row in zip(y, rows):
                m, lo, hi = row[1 + c]
                ax.plot([lo, hi], [yy, yy], color=col, lw=2, solid_capstyle="round")
                ax.plot(m, yy, "o", ms=6, color=col, mec="white", mew=1.5)
            ax.axvline(0, color=INK2, lw=0.8)
            ax.set_yticks(y, [row[0] for row in rows])
            ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
            ax.set_xlabel(f"Difference ({unit})", fontsize=8)
            if r == 0: ax.set_title(title, fontsize=9, color=INK)
    axs[0, 0].text(-0.02, 1.16, "Emre, held-out evaluation", transform=axs[0, 0].transAxes, fontsize=8.5, color=INK, weight="bold", ha="right")
    axs[1, 0].text(-0.02, 1.04, "Mine, STDP on index", transform=axs[1, 0].transAxes, fontsize=8.5, color=INK, weight="bold", ha="right")
    fig.tight_layout(); fig.savefig(f"{HERE}/fig2_controls.png", dpi=200); plt.close(fig)


def fig_frontend():
    res = json.load(open(f"{IDX}/e1_index.json"))
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for enc, col, lab in [("dinov2", BLUE, "DINOv2 CLS"), ("pixels", ORANGE, "Pixels")]:
        pcs = [8, 16, 32, 128]
        v = [np.mean([r["test_auc"] for r in res if r["layer"] == "img" and r["enc"] == enc and r["n_pc"] == p and r["whiten"]])
             for p in pcs]
        ax.plot(pcs, v, "-o", color=col, lw=2, ms=6, mec="white", mew=1.5, label=lab)
        ax.text(128 * 1.08, v[-1], lab, color=INK2, fontsize=8, va="center")
    ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
    ax.text(40, 0.515, "chance", fontsize=7.5, color=INK2)
    ax.set_xscale("log", base=2); ax.set_xticks([8, 16, 32, 128], ["8", "16", "32", "128"])
    ax.set_xlim(7, 220); ax.set_ylim(0.4, 1.03)
    ax.set_xlabel("Principal components (whitened)"); ax.set_ylabel("Held-out attachment AUC")
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(f"{HERE}/fig3_frontend.png", dpi=200); plt.close(fig)


def fig_inference():
    E = json.load(open(f"{IDX}/e4_human_noise.json"))
    R, K = E["sim_sig_rate"], E["kind"]
    names = [n for n in R["pooled"] if K[n] == "null" and "movement" not in n]
    y = np.arange(len(names))[::-1]
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.axvline(0.05, color=INK2, lw=0.8, ls=":")
    ax.text(0.058, y[0] + 0.35, "nominal 5%", fontsize=7.5, color=INK2)
    for yy, n in zip(y, names):
        a, b = R["pooled"][n], R["paired"][n]
        ax.plot([b, a], [yy, yy], color=GRID, lw=2, zorder=1)
        ax.plot(a, yy, "o", ms=7, color=ORANGE, mec="white", mew=1.5, zorder=2)
        ax.plot(b, yy, "o", ms=7, color=BLUE, mec="white", mew=1.5, zorder=2)
    ax.set_yticks(y, names)
    ax.set_xlim(0, 0.75)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("False-positive rate on a true null (200 simulated sessions, human noise)")
    ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.plot([], [], "o", color=ORANGE, label="Paper's pooled mixed model")
    ax.plot([], [], "o", color=BLUE, label="Paired t-test on participant means")
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.45, 1.04), ncol=2)
    fig.tight_layout(); fig.savefig(f"{HERE}/fig4_inference.png", dpi=200); plt.close(fig)


def fig_questionnaire():
    Q = json.load(open(f"{IDX}/q_target.json"))
    A, B, D, E = Q["A"], Q["B"], Q["D"], Q["E"]
    hum = [("FDI facilitation (MEP)", B["R"], B["R_ci"]), ("Ownership (Q1, Q4)", A["ownership"]["R"], A["ownership"]["R_ci"]),
           ("Q1 alone (paper's 'ownership')", A["Q1"]["R"], A["Q1"]["R_ci"]),
           ("Disownership (Q3, Q5, Q7)", A["disownership"]["R"], A["disownership"]["R_ci"]),
           ("Agency (Q2, −Q6)", A["agency"]["R"], A["agency"]["R_ci"])]
    mod = [("Model: attachment a (MEP gate)", D["v1"]["a"]["R"]), ("Model: full-body evidence f", D["v1"]["f"]["R"]),
           ("Q1-gated model: its MEP facilitation", E["qgate_Q1"]["R_mep_mean"])]
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    rows = len(hum) + len(mod)
    y = np.arange(rows)[::-1]
    for yy, (n, r, c) in zip(y[:len(hum)], hum):
        ax.plot(c, [yy, yy], color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(r, yy, "o", ms=7, color=BLUE, mec="white", mew=1.5)
    for yy, (n, r) in zip(y[len(hum):], mod):
        ax.plot(r, yy, "D", ms=6.5, color=ORANGE, mec="white", mew=1.2)
    ax.axhline(y[len(hum)] + 0.5, color=GRID, lw=0.8)
    for x, lab in ((0, "= DH"), (1, "= FB")):
        ax.axvline(x, color=INK2, lw=0.8, ls=":")
        ax.text(x, y[0] + 0.7, lab, ha="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y, [h[0] for h in hum] + [m[0] for m in mod])
    ax.set_xlim(-0.65, 1.75); ax.set_ylim(y[-1] - 0.6, y[0] + 1.1)
    ax.set_xlabel("Where the upper limb falls: (UL − DH) / (FB − DH)")
    ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.plot([], [], "o", color=BLUE, label="Human, 95% CI"); ax.plot([], [], "D", color=ORANGE, label="Model (v1)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{HERE}/fig5_questionnaire.png", dpi=200); plt.close(fig)


def fig_fovea():
    FO = f"{SNN}/replication_index/fovea/out"
    E = json.load(open(f"{FO}/eval_fovea.json"))["controls"]
    T = json.load(open(f"{FO}/transfer_fovea.json"))
    rows = [("v1: whole scene", "v1"), ("FP2: hand crop + scene (primary)", "FP2"), ("F2: hand crop alone", "F2"),
            ("FP3: larger crop + scene", "FP3"), ("FP2, OpenCLIP", "FP2_clip"), ("FP2, low-level", "FP2_low")]
    tr = [("STDP, trained on the other pair", "stdp_FP2"), ("Linear probe, trained on the other pair", "probe_FP2")]
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.4), sharey=True)
    n = len(rows) + len(tr)
    y = np.arange(n)[::-1]
    for c, (title, key, ckey, other) in enumerate([("Stub − gap stub", "stub_gap", "stub_gap_ci", "window"),
                                                   ("Arm window − hand window", "arm_hand", "arm_hand_ci", "stub")]):
        ax = axs[c]
        for yy, (lab, v) in zip(y[:len(rows)], rows):
            m, (lo, hi) = E[v][key], E[v][ckey]
            ax.plot([lo, hi], [yy, yy], color=BLUE, lw=2, solid_capstyle="round")
            ax.plot(m, yy, "o", ms=6.5, color=BLUE, mec="white", mew=1.4)
        for yy, (lab, v) in zip(y[len(rows):], tr):
            o = T[f"{v}_train-{other}"]
            ax.plot(o["test_ci"], [yy, yy], color=ORANGE, lw=2, solid_capstyle="round")
            ax.plot(o["test_diff"], yy, "D", ms=6, color=ORANGE, mec="white", mew=1.2)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.axhline(y[len(rows)] + 0.5, color=GRID, lw=0.8)
        ax.set_title(title, fontsize=9, color=INK)
        ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.set_xlabel("Difference (normalised rate)", fontsize=8)
    axs[0].set_yticks(y, [r[0] for r in rows] + [t[0] for t in tr])
    fig.tight_layout(); fig.savefig(f"{HERE}/fig6_fovea.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    fig_paper(); fig_controls(); fig_frontend(); fig_inference(); fig_questionnaire(); fig_fovea()
