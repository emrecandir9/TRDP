---
title: "Learned attachment on the index-finger dataset: the STDP model compared with Emre's frozen evaluation"
subtitle: "TRDP2 — exploratory comparison model, index-dataset port"
date: "19 November 2026"
geometry: margin=2.2cm
fontsize: 10pt
colorlinks: true
---

**Corrections, 28 December 2026.** The text below is the record of 19 November 2026. No number was changed.
Read it with these corrections; the final project report uses the corrected wording.

- The frozen evaluation's effects (H2, ungated, H1 and so on) are in within-instance z units, not spikes.
- On the stub pair, H2 was not the only frozen model with a positive difference (OpenCLIP): H1 (+0.78), H2 at c⁺
  (+0.74) and the ungated network (+0.55) were positive too. Only H2 was positive on both pairs.
- A probe AUC of 1.000 on a control pair shows that the two images of the pair can be told apart. It does not show
  that connection itself is decoded.
- The reference study showed virtual-reality scenes, not videos of real hands.
- STDP with random, untrained layers also meets P1, P2, P3, S1 and S2 (contrast 0.27, detached-hand ratio 0.28), so
  meeting them does not show that STDP learning is needed.
- The 8-component front end was chosen by training accuracy averaged over the leave-one-identity-out folds, so all 20
  identities contributed to the choice.
- That a model readout falls inside a wide human interval is a consistency check, not evidence for a mechanism.

# Summary

This report ports the unsupervised STDP model from the thumb dataset (report of 17 November) to Emre's
480-family index-finger dataset. It compares the result with Emre's frozen held-out evaluation, taken from the
latest push of his repository (commit `9468224`, 12 November 2026). Both projects read the same frozen image
features. Everything here was run after his freeze and is **exploratory**; none of it enters his evaluation.

Main findings:

1. **The thumb result carries over.** With the same 8-component DINOv2 front end and the same session code,
   the gated circuit matches 10.65 of 11 Table 2 verdicts, 14.5 of 18 Fig. 2 / Table 3 verdicts and 9.6 of 10
   ratio contrasts (thumb: 10.7, 14.2, 9.0). The ranking of the four circuits is unchanged.
2. **Under Emre's own criteria the model meets five of six.** Scored with his §5.2 definitions, v1 meets P1,
   P2, P3, S1 and S2. On S2, the one blind criterion, its upper-limb / full-body ratio is 0.90 (his H2: 0.96;
   human 0.77 [0.34, 1.78]).
3. **It fails S3(a), the matched controls, exactly like his learned models.** On stub − gap stub and arm
   window − hand window, v1 is near zero, as are his H2-learned and visible-area gate. Only a gate built from
   forearm continuity predicts the connected member larger: his H2, and my circuit when its learned
   attachment signal is replaced by his continuity value.
4. **The failure is in the STDP attachment layer.** Its attachment evidence tracks how much arm is visible,
   not whether it connects to the hand. Four low-level image statistics fit the paper's three displays as well
   as DINOv2 does.
5. **The context signal still matters.** With the old 128-component front end, the detached-hand ratio is
   0.71 and S1 fails, almost exactly as for his ungated network (0.66).
6. **The paper comparison is a consistency check, not evidence of mechanism.** The model misses the paper's
   ADM upper-limb facilitation and its graded ownership (FB > UL > DH). Magnitudes are not comparable, 7 of
   the 11 Table 2 verdicts are nulls, and the oracle and low-level baselines match as well (Section 7).
7. **The detached-hand leak is fixed on the paper's display.** With the 8-component front end the attachment
   evidence for the detached-hand silhouette is 0.00 (was 0.76), and its FDI movement effect is zero: −0.004
   normalised units, never significant (earlier front end: +0.178, significant in every session). The leak
   remains on the rectangle detached hand and the hand-only control, which were never trained on (Section 6).
8. **Calibrated to the paper's own trials, the noise is larger and partly structured by block, and the paper's
   analysis is miscalibrated under it.** Its pooled mixed model gives 34–68% false positives on display
   comparisons that are truly zero. With a calibrated test, the paper's data support 4 of its 18 Fig. 2 /
   Table 3 effects; the ADM upper-limb effects and the FDI static display differences do not survive. Scored
   against those verdicts with the same test, v1 reproduces 3.88 of the 4 effects and 12.7 of the 14 nulls,
   at the level of the oracle (Section 8).
9. **The questionnaire is a separate target, and the model fits it with a second signal.** Ratings place the
   upper limb close to the detached hand (display ratio 0.29 for ownership); MEPs place it with the full body
   (0.80). The model's attachment evidence matches the MEPs (0.98) and its full-body evidence matches the
   ratings (0.37). A model gated by the questionnaire reproduces 1.4 of 4 MEP effects, and individual ownership
   does not predict individual facilitation, so the paper's mediation claim is not supported (Section 9).
10. **A view of the hand does not fix the controls, because the paper's displays cannot teach connection.**
   With a hand-centred crop plus the scene, the STDP layer keeps the paper displays but still fails both pairs
   (stub − gap stub −0.18 [−0.30, −0.05]). Connection is linearly decodable from the features (AUC 1.000), but
   no learner trained on the three displays picks it up. Trained on one control pair, a linear readout
   transfers to the other (+0.15 [0.08, 0.22]) in one direction; the STDP layer does not (Section 10).

# 1 What was compared

| | Thumb replication (17 Nov) | Index port (19 Nov) |
|---|---|---|
| Stimuli | My 235 thumb families | Emre's 480 index-finger families, 20 sources |
| Image features | Re-encoded by my pipeline | Emre's frozen `features.npz`, identical to the 11 Nov freeze |
| Train / test | My folds | Leave one source out; 32 gender-matched participants (21 F, 11 M) |
| Displays trained on | Full body (FB), upper limb (UL), detached hand (DH) | Same three |
| Displays never trained on | None | 8 controls: stub, gap stub, arm window, hand window, scrambled, occluded wrist, rectangle DH, hand only |
| Session and analysis | `replication/e3_session.py` | Same code, unchanged |

The variants differ only in how the attachment evidence `a` is formed:

- **v1**: STDP layer on DINOv2, 8 principal components, whitened (chosen in E1, Section 6).
- **v1_clip**, **v1_low**: the same layer on OpenCLIP, or on 4 low-level image statistics.
- **v0**: the earlier front end (DINOv2, 128 components, whitened).
- **v1_rand**: plasticity off. **v1_shuf**: training labels shuffled (null).
- **oracle**: `a` is the true attached label. **rule**: `a` is Emre's forearm-continuity value
  (`data/context_continuity.json`); the movement layer is my learned one.

Each participant holds out one source; the 21 female and 11 male participants cycle over the 10 female and 10
male sources. Movement evidence `m` comes from a second STDP layer on movement − static differences.

# 2 Emre's frozen evaluation

The repository is 37 commits ahead of the code tarball (`3c280cd`) in the share. The new material is the
held-out evaluation, frozen on 11 November (`config/freeze.json`, tag `freeze-2026-11-11`) and scored once,
plus an exploratory analysis of the controls run after it. The feature manifest hash in the freeze matches my
local copy.

His decision rule was met. The primary model H2 (spiking network with a hand-designed forearm-continuity
gate, OpenCLIP) passes P1–P3 and S1–S3. The blind prediction holds: Δ(UL) = 1.54 [1.34, 1.73], 0.96 of the
full-body effect. His own caveats: the ungated network transfers to the upper limb in the same way; the
visible-area gate, H2-learned and salience also meet the paper-display criteria; only the matched controls
separate the accounts, and they have no human data.

Table 1. Emre's held-out effects (spikes, as simulated, 200 network instances each).

| Model | C_FDI [95% CI] | Δ(FB) | Δ(UL) | S1 ratio | S2 ratio |
|------------|------------|-----|-----|--------|-----|
| H2 (attachment gate) | +1.56 [1.34, 1.75] | +1.61 | +1.54 | 0.01 | 0.96 |
| Ungated network | +0.46 [0.25, 0.67] | +1.38 | +1.32 | 0.66 (fails) | 0.96 |
| Visible-area gate | +1.36 [1.18, 1.53] | +1.71 | +1.14 | 0.04 | 0.67 |
| H2-learned | +1.17 [0.86, 1.48] | +1.21 | +1.19 | 0.02 | 0.98 |
| H4 (familiarity) | +0.82 [0.59, 1.03] | +1.40 | +0.28 | 0.03 | 0.20 (fails) |
| H1 (salience) | +0.98 [0.62, 1.26] | +1.38 | +1.33 | 0.28 | 0.96 |
| H0 (hand only) | +0.01 [−0.04, 0.06] | +1.74 | +1.74 | 1.00 (fails) | 1.00 |

Criteria (his `docs/analysis-spec.md` §5.2): P1 C_FDI = mean(Δ FB, Δ UL) − Δ DH > 0; P2 Δ FB and Δ UL > 0; P3 C
positive in ≥ 80% of initialisations; S1 Δ DH / mean(Δ FB, Δ UL) in [−0.67, 0.38]; S2 Δ UL / Δ FB in
[0.34, 1.78]; S3(a) on both matched control pairs the model exceeds a low-level comparison model.

# 3 Paper targets: thumb vs index

The gated circuit on v1 replicates the paper as well on the index dataset as on the thumb (Figure 1). Scores
are matches to the paper's Table 2 (of 11), Fig. 2 / Table 3 pairs (of 18) and ratio contrasts (of 10), mean
of 20 noisy sessions at the default setting (g = 0.3, cv = 0.35, s = 0).

![Paper ratio contrasts matched, thumb vs index, per variant and circuit.](fig1_paper_targets.png){width=88%}

Table 2. All three paper scores.

| Variant · circuit | Thumb T2 / pairs / ratio | Index T2 / pairs / ratio |
|---|---|---|
| v1 · gated | 10.70 / 14.20 / 9.00 | 10.65 / 14.50 / 9.60 |
| v1 · graded-half | 9.55 / 17.15 / 8.95 | 9.85 / 16.30 / 9.60 |
| v1_clip · gated | — | 10.60 / 14.55 / 9.65 |
| v1_low · gated | — | 10.70 / 14.60 / 9.50 |
| rule · gated | — | 10.50 / 14.45 / 9.75 |
| oracle · gated | 10.60 / 14.55 / 9.65 | 10.60 / 14.55 / 9.65 |
| v1_rand · gated | 9.90 / 13.50 / 3.60 | 10.60 / 13.80 / 6.40 |
| v0 · gated | 9.70 / 12.95 / 3.00 | 9.10 / 11.45 / 1.50 |
| v1 · additive | 9.80 / 13.45 / 3.40 | 10.40 / 13.50 / 5.30 |
| v1 · embodiment | 8.65 / 12.35 / 4.25 | 8.70 / 12.80 / 4.70 |
| v1 · resonance | 8.95 / 10.85 / 1.45 | 9.45 / 11.45 / 2.40 |
| v1_shuf · gated (null) | 7.85 / 9.40 / 0.95 | 7.80 / 9.30 / 0.50 |

- Gated beats additive, embodiment and resonance on both datasets; the shuffled null fails on both.
- Random STDP weights do much better on index (6.4 vs 3.6 ratios): the attached / detached split is easier to
  read out of these images.
- v1, CLIP, 4 low-level statistics and Emre's rule are indistinguishable (9.5–9.75 ratios). The paper's
  three displays do not tell these accounts apart.

# 4 Emre's criteria applied to the STDP model

Scored with his §5.2 definitions, v1 meets P1, P2, P3, S1 and S2 and fails S3(a): the same profile as his
H2-learned (Table 3). My Δ are noise-free gated-circuit readouts in normalised rate, not spikes, so only signs,
ratios and whether an interval excludes 0 are comparable. Intervals: 95% hierarchical bootstrap, sources then
participants within source (5,000 draws). P3 counts participants, where his counts initialisations. The S3(a)
reference is v1_low, the closest analogue to his refitted visible-area gate.

Table 3. Emre's criteria on the 32 index participants.

| Variant | C [95% CI] | S1 | S2 | C > 0 | Fails |
|------------|------------|----|----|----|--------|
| v1 (DINOv2) | +0.41 [0.38, 0.43] | 0.00 | 0.90 | 100% | S3(a) |
| v1_clip | +0.44 [0.41, 0.47] | −0.02 | 0.86 | 100% | S3(a) |
| v1_low (4 statistics) | +0.43 [0.41, 0.45] | 0.00 | 0.91 | 100% | (S3(a) reference) |
| v1_rand | +0.27 [0.20, 0.33] | 0.28 | 0.98 | 94% | S3(a) |
| v0 | +0.11 [0.03, 0.18] | 0.71 | 0.92 | 78% | P3, S1, S3(a) |
| oracle | +0.51 [0.51, 0.51] | 0.00 | 1.00 | 100% | S3(a) |
| rule (Emre's forearm value) | +0.48 [0.47, 0.49] | 0.00 | 0.88 | 100% | none |
| v1_shuf (null) | −0.00 [−0.03, 0.03] | — | — | 44% | all |

- **S2, the one blind criterion.** v1 gives 0.90 and his H2 0.96; the human point is 0.77. Both lie inside the
  human interval.
- **S1.** v1 gives 0.00, his H2 0.01. The earlier front end v0 fails at 0.71, close to his ungated network
  (0.66): a context signal that does not separate DH from FB lets the detached hand facilitate.
- **What P1–S2 cannot do.** They do not separate any working variant from another, including 4 low-level
  statistics.

# 5 Matched controls

On both control pairs every learned attachment estimate, mine and Emre's, is near zero. Only a gate built
from forearm continuity predicts the connected member larger (Figure 2, Table 4). A positive difference means
the connected display (stub, arm window) facilitates more than its disconnected match (gap stub, hand
window).

![Matched control pairs, mean and 95% interval. Top: Emre's held-out evaluation (spikes). Bottom: STDP on index (normalised rate). Scales differ between rows.](fig2_controls.png){width=95%}

Table 4. Matched control pairs, mean [95% CI].

| Model | Encoder | Stub − gap stub | Arm − hand window |
|---|---|---|---|
| Emre H2 (forearm gate) | OpenCLIP | **+1.36 [1.18, 1.55]** | **+0.35 [0.26, 0.44]** |
| Emre H2 (forearm gate) | DINOv2 CLS | +0.03 [−0.04, 0.12] | **+0.68 [0.47, 0.91]** |
| Emre ungated | OpenCLIP | +0.55 [0.44, 0.65] | −0.03 [−0.08, 0.02] |
| Emre H2-learned | OpenCLIP | −0.05 [−0.14, 0.04] | +0.04 [−0.05, 0.13] |
| Emre visible-area gate | OpenCLIP | −0.05 [−0.13, 0.02] | +0.00 [−0.08, 0.09] |
| Mine: rule | DINOv2 | **+0.36 [0.32, 0.41]** | **+0.35 [0.31, 0.39]** |
| Mine: v1 | DINOv2 | −0.03 [−0.11, 0.04] | −0.01 [−0.12, 0.10] |
| Mine: v1_clip | OpenCLIP | −0.14 [−0.31, 0.04] | −0.01 [−0.09, 0.08] |
| Mine: v1_low | 4 statistics | −0.06 [−0.12, −0.01] | +0.02 [−0.04, 0.10] |
| Mine: v1_rand | DINOv2 | +0.09 [−0.04, 0.22] | +0.02 [−0.09, 0.13] |

Emre's rows: spikes, from `docs/evaluation/controls_all_models_exploratory.md` (post hoc, not declared before his
freeze). Mine: normalised rate. Bold: the interval excludes 0 in the predicted direction.

- The learned attachment evidence follows visible arm, not connection. Stub (0.07) and gap stub (0.17) both
  read as detached; arm window (0.64) and hand window (0.59) both read as half attached.
- Replacing the learned `a` with Emre's continuity value is enough to pass both pairs. The failure is in the
  STDP attachment layer, not in the movement layer or the gated circuit.
- Emre's H2 is encoder-dependent here: with DINOv2 CLS it loses the stub pair, and with DINOv2 mean-patch
  both pairs.

# 6 Front end

The E1 choice carries over: 8 whitened DINOv2 components give a held-out attachment AUC of 1.000 on index
(thumb: 0.99, from 0.81 before the fix). More components break generalisation again (Figure 3).

![Held-out attachment AUC of the STDP image layer against the number of whitened principal components (leave one source out).](fig3_frontend.png){width=62%}

Table 5. Selected E1 front ends on index.

| Image layer | Train AUC | Held-out AUC | Mean `a` on DH |
|---|---|---|---|
| DINOv2, 8 PCs, whitened (v1) | 1.000 | 1.000 | 0.00 |
| DINOv2, 128 PCs, whitened (v0) | 0.993 | 0.488 | 0.76 |
| Low-level, 4 statistics | 1.000 | 1.000 | 0.00 |
| Pixels, 8 PCs, unwhitened | 1.000 | 1.000 | 0.00 |

The last two rows are the problem the controls expose: features with no notion of a body separate the
paper's displays perfectly.

## 6.1 Did the fix remove the detached-hand facilitation?

Yes, on the paper's detached-hand display (the silhouette on black). The attachment evidence falls to 0.00, so
the gated circuit sends no movement drive to FDI, and the movement effect in that display is zero under both
noise models (Table 6). The human effect is also zero (−0.039 z, paired p = 0.59). The baseline MEP itself is
of course not zero: the effect that disappears is the movement-related facilitation.

Table 6. FDI movement effect on the detached hand (moving − static).

| Front end | Noise | Effect | Sessions significant | Matches the paper (n.s.) |
|---|---|---|---|---|
| v1 (8 PCs) | Assumed (cv 0.35) | −0.004 z | 0% | 100% |
| v0 (128 PCs) | Assumed (cv 0.35) | +0.178 z | 100% | 0% |
| v1 (8 PCs) | Human (Section 8) | +0.003 z | 16% (10% +, 6% −) | 84% |
| oracle | Human (Section 8) | +0.003 z | 14% | 86% |
| v0 (128 PCs) | Human (Section 8) | +0.185 z | 96% | 4% |

Noise-free, the movement-driven facilitation Δ for the detached hand is 0.000 for v1, against 0.263 for v0 and
0.427 for the full body. The 16% of v1 sessions that come out significant under human noise are the paper
test's false positives: the oracle, whose detached-hand drive is exactly 0, shows the same rate.

The fix holds only for the display the layer was trained on. On displays never seen in training, the leak
returns: Δ = 0.276 for the rectangle detached hand (Emre measured 0.80 palm widths of forearm in that
rectangle) and 0.178 for hand only. This is the same failure the matched controls show (Section 5).

# 7 Validity of the comparison with the paper

The model is close to the paper on its robust index-finger (FDI) pattern and misses two secondary effects.
The comparison is valid as a consistency check on signs, verdicts and normalised ratios, not as evidence
that the model has the paper's mechanism. All figures below are for v1 · gated on index, 20 sessions.

## 7.1 What matches and what does not

Table 7. Paper verdicts by group, share of sessions matching the paper (assumed noise).

| Paper effect | Paper | Model match |
|---|---|---|
| FDI movement facilitation: FB, UL | Present | 100% |
| FDI movement facilitation: DH | Absent | 100% |
| FDI, moving and static: FB − DH, UL − DH | Positive | 100% |
| FDI, moving and static: UL − FB | Not significant | 70–80% |
| ADM movement facilitation: UL | Present | 0% |
| ADM, moving: UL − DH, UL − FB | Positive | 0% |
| ADM: all other verdicts | Not significant | 100% |
| Ownership ordering FB > UL > DH | Graded | FB ≈ UL ≫ DH (FB − UL p = 0.63) |

- The normalised condition ratios are almost identical to the paper's (e.g. 0.52 vs 0.51, 1.03 vs 1.04,
  −0.005 vs −0.008), which is why 9.6 of 10 ratio contrasts pass.
- On Emre's human intervals, UL / FB = 0.90 (human 0.77 [0.34, 1.78]) and DH / mean(FB, UL) = 0.00 (human
  [−0.67, 0.38]).
- The three ADM misses account for the missing Fig. 2 / Table 3 verdicts. The model has no variable that
  could produce them; the thumb report needed a post-hoc full-body signal to recover them. Section 8 shows
  that none of the three survives a calibrated test on the paper's own trials.

## 7.2 What can and cannot be compared

The session mirrors the paper's design: 32 gender-matched participants, three counterbalanced blocks, the
paper's ±2 SD trimming, its normalisation and its mixed model. The index dataset is also a closer match to the
paper than the thumb one: the paper used index-finger movement with FDI as the target muscle. So signs,
significance verdicts and within-condition ratios can be compared directly. Six caveats limit what follows
from that.

1. **Magnitudes are not comparable.** The model's output is a normalised firing rate, not an MEP amplitude in
   mV. Only signs, ratios and verdicts carry over.
2. **The Table 2 score flatters the model.** 7 of its 11 verdicts are "not significant", and a null is easy
   to match. The ratio contrasts and the pair verdicts are the more informative scores.
3. **The match is largely built in.** The oracle (true attachment labels) scores the same as v1, and so do 4
   low-level image statistics. Any input that separates DH from FB / UL reproduces the pattern once it goes
   through the gated circuit. The match shows the gated circuit is sufficient; it does not show that the
   model learned body attachment, and the matched controls (Section 5) show that it did not.
4. **The stimuli are not the paper's.** Emre's images are AI-generated (20 synthetic identities, a static and
   a movement frame per family), not the paper's video stimuli. Any match holds for these images only.
5. **The paper's own analysis is miscalibrated.** In the thumb E4 analysis the pooled trial-level mixed model
   gave 18–21% FDI false positives under assumed noise. Under the noise measured in the paper's trials it gives
   34–68% on display comparisons (Section 8). Some paper verdicts are therefore likely false positives, so
   missing one is not necessarily a model failure.
6. **Analysis choices were made on these data.** The front end (8 components) was chosen in E1 on training
   sources only, but on this dataset. The noise is now calibrated to the paper's trials and g to its
   full-body FDI effect (Section 8); the earlier gain and spill-over sweeps were run on the thumb dataset only.

## 7.3 What can be claimed

On the paper's three displays, an unsupervised STDP model with a gated circuit reproduces the robust FDI
pattern and the human ratio intervals. It does not reproduce the ADM upper-limb effect or graded ownership.
Because a low-level baseline does equally well on those displays, they cannot separate an attachment
account from a visual one; only the matched controls can, and there the learned model fails.

# 8 Noise calibration from the paper's trials

The simulated MEP noise is now taken from the paper's own trials, not assumed. The authors' public OSF deposit
(osf.io/473wg, `MEPs_amplitude.csv`) holds 11,280 MEPs from the 32 participants, before the paper's
exclusions. It has no trial number or block order, so within-block effects cannot be measured.

## 8.1 The measured noise

A mixed model per muscle on ln(mV) separates four sources of variation: participant baseline, participant
deviation in movement effect, block (participant × display, shared by its static and moving trials) and trial
(REML, statsmodels MixedLM).

Table 8. Noise components, SD in ln units.

| Component | Assumed before | FDI | ADM |
|---|---|---|---|
| Trial | 0.35 | 0.53 | 0.59 |
| Block (participant × display) | 0 | 0.38 | 0.35 |
| Participant | 0.30 | 0.66 | 0.74 |
| Movement effect across participants | 0 | 0.10 | 0.11 |
| Static baseline (DH) | 1.5 mV / 0.75 mV | 1.06 mV | 0.60 mV |

- The tails are heavier than lognormal (excess kurtosis 2.2 and 2.1). The two muscles share noise: correlation
  0.68 across participants and 0.76 across blocks; about 0.48 across trials, an estimate only, because the two
  muscles' exclusions differ in 52% of cells and rows cannot be paired pulse by pulse.
- Human movement effects (ln): FDI +0.154 (FB), +0.125 (UL), −0.014 (DH); ADM +0.071, +0.077, −0.009. ADM
  facilitates as much in the full body as in the upper limb, at about half the FDI effect.
- The session simulator now draws all components jointly for the two muscles, with Student-t trial noise
  matched to that kurtosis (`e3_session.py`, `noise=`). Refitting the same model to simulated sessions recovers
  the human values (SDs within about 0.05; exclusion rate 5.0% against 4.6%; `check_noise.py`).
- The facilitation gain g is set so that the model's full-body FDI effect equals the human one: g = 0.465 (was
  0.30). The upper-limb effect is then a prediction: 0.140 against the human 0.125.

## 8.2 The paper's analysis under its own noise

Under the measured noise the paper's pooled mixed model is far too liberal on comparisons between displays
(Figure 4). The cause is the block variance: displays were run in separate blocks, and a model with only a
participant intercept treats a block's 30 trials as independent evidence. A paired t-test on participant cell
means (participant as the unit, Emre's choice for his human target) stays at the nominal rate. A mixed model
with a block variance component overcorrects: about 1% false positives and 12% power on real effects.

![False-positive rate of the paper's analysis and of a paired test on participant means, on comparisons with a true effect of zero (oracle gated model, human noise, 200 sessions, N = 32).](fig4_inference.png){width=88%}

Movement effects are tested within a block and are less affected: on null movement effects the pooled model
gives 2–4% for ADM and 12% for FDI in the detached hand, the paired test 3–5%.

## 8.3 The paper's verdicts under a calibrated test

Re-tested with the paired test, 13 of the paper's 18 Fig. 2 / Table 3 verdicts stand. Five do not, and each of
them is a comparison between displays or a weak ADM effect (Table 9).

Table 9. The paper verdicts that change under the paired test (paper preprocessing; all others unchanged).

| Comparison | Paper | Pooled p (refit) | Paired p | Paired verdict |
|---|---|---|---|---|
| ADM movement effect, UL | Significant | 0.014 | 0.136 | Not significant |
| ADM moving: UL − DH | Significant | 0.001 | 0.127 | Not significant |
| ADM moving: UL − FB | Significant | 0.008 | 0.443 | Not significant |
| FDI static: FB − DH | Significant | 0.003 | 0.413 | Not significant |
| FDI static: UL − DH | Significant | 0.002 | 0.215 | Not significant |

What survives is 4 effects: FDI facilitation in the full body (p < 0.001) and upper limb (p = 0.001), and FDI
moving full body > detached hand and upper limb > detached hand (both p = 0.005). This is the pattern Emre
names robust (his P1 and P2). The two effects that neither model reproduced, ADM in the upper limb and graded
ownership in the MEPs, are not supported by the data under this test.

## 8.4 The model scored like-for-like

Each model is now scored on the same noise and the same test as the human data, against the human verdicts
under that test (50 sessions per model). Because 14 of the 18 targets are nulls, the score is split.

Table 10. Matches to the human paired-test verdicts (human noise, g calibrated).

| Model · circuit | Real effects (of 4) | Nulls (of 14) |
|---|---|---|
| oracle · gated | 4.00 | 12.28 |
| **v1 · gated** | **3.88** | **12.68** |
| v1_clip · gated | 3.92 | 12.48 |
| v1_low · gated | 3.88 | 12.56 |
| rule · gated | 3.98 | 12.28 |
| v1_rand · gated | 3.16 | 12.84 |
| v0 · gated | 2.12 | 12.60 |
| v1 · additive | 3.16 | 11.80 |
| v1 · embodiment | 2.02 | 11.60 |
| v1 · resonance | 2.44 | 12.42 |
| v1_shuf · gated (null) | 0.20 | 13.26 |

- v1 is at the oracle's level: the learned attachment loses nothing measurable against perfect labels on
  these displays. The ranking of circuits is the same as under the assumed noise.
- The low-level front end again matches v1, so this test, like the earlier ones, cannot separate an
  attachment account from a visual one.
- Under the paper's own pooled analysis, scores fall for every model (v1: 9.6 / 11.9 / 5.8; oracle: 9.7 /
  12.0 / 6.6 for Table 2 / pairs / ratios). The earlier 10.65 / 14.5 / 9.6 relied on noise that was too small.
- Letting ADM share a fraction s = 0.40 of the drive (set to the human ADM full-body effect) does not help:
  ADM is not significant in the human data under the paired test, and the score falls to 15.5 of 18.

## 8.5 One mismatch left: static attachment

v1's main miss is FDI static FB − DH, predicted significant in 48% of sessions and not significant in the
humans. The gated drive a(1 + m) gives an attached static hand drive a, so the model predicts a static
full-body advantage of 0.18 ln; the human value is 0.055 (not significant). A post-hoc strict gate, drive
2·a·m (g = 0.197 for the same full-body effect), removes the static effect but under-predicts the moving
full body − detached hand difference (0.15 against the human 0.22). It scores 2.66 of 4 effects and 13.3 of 14
nulls. The human data lies between the two circuits, at a static drive of roughly a third of the gated one;
fitting that weight would set one more parameter on a non-significant estimate, so it is left open.

# 9 The questionnaire as a second target

The questionnaire and the MEPs follow different display patterns, so a single ownership signal cannot drive
both. The model already has two learned signals that fit them separately: its attachment evidence `a` follows
the MEPs, its full-body evidence `f` follows the questionnaire. Participants rated each display once, after its
block, on a −3 to 3 scale (deposit `Embodiment_Quesionnaire.csv`, 32 participants; `q_target.py`).

## 9.1 Two different display patterns

Table 11. Human questionnaire and FDI facilitation by display (paired Wilcoxon at N = 32, Holm over the three
display pairs; facilitation: z(moving) − z(static), paper preprocessing).

| Measure | FB | UL | DH | FB vs UL p | UL vs DH p | R [95% CI] |
|---|---|---|---|---|---|---|
| FDI facilitation (z) | +0.31 | +0.24 | −0.04 | 0.53 (t) | 0.005 (t) | 0.80 [0.31, 1.67] |
| Q1 (paper's ownership item) | +0.53 | −1.31 | −2.12 | < 0.001 | 0.002 | 0.31 [0.13, 0.45] |
| Ownership (Q1, Q4) | +0.02 | −1.38 | −1.94 | < 0.001 | 0.003 | 0.29 [0.08, 0.44] |
| Disownership (Q3, Q5, Q7) | −0.47 | −1.41 | −1.54 | < 0.001 | 0.30 | 0.13 [−0.13, 0.30] |
| Agency (Q2, −Q6) | −0.86 | −1.91 | −1.94 | < 0.001 | 0.58 | 0.03 [−0.30, 0.23] |

R = (UL − DH) / (FB − DH) places the upper limb between the detached hand (0) and the full body (1), so it
compares patterns across measures with different units (Figure 5).

- **The MEPs treat the upper limb like the full body; the questionnaire treats it almost like the detached
  hand.** Facilitation does not differ between FB and UL (p = 0.53). Q1 and the three composite scores fall by
  0.9 to 1.8 points from FB to UL (all p < 0.001).
- **The two patterns differ.** R_MEP − R exceeds 0 for disownership (+0.68 [0.16, 1.53]) and agency (+0.77
  [0.24, 1.66]); for ownership and Q1 the interval just reaches 0 (+0.51 [−0.02, 1.49], +0.50 [−0.01, 1.38]).
- **The paper's questionnaire statistics are inflated.** It reports Wilcoxon z between −117 and +36; with 32
  paired participants |z| cannot exceed about 4.9. At N = 32, UL > DH holds only for Q1 and ownership, not for
  agency or disownership, where the paper reports it (z 4.6 to 10).
- Q1 asks whether "the virtual environment was real", which is closer to presence than to ownership of the hand.

![Where the upper limb falls between the detached hand (0) and the full body (1), for each human measure and for the model's readouts.](fig5_questionnaire.png){width=88%}

## 9.2 The model's two readouts

The image layer gives two evidences, read out from the same unsupervised STDP layer (its neurons labelled on
the training displays): `a` (attached hand) gates the movement drive, and `f` (full body) is a second readout
that the MEP circuit does not use. Neither was fitted to the questionnaire.

Table 12. Display ratio R of the model readouts (block means, 32 participants).

| Variant | `a` (MEP gate) | `f` (full body) |
|---|---|---|
| v1 (DINOv2) | 0.98 | 0.37 |
| v1_clip | 1.02 | 0.26 |
| v1_low (4 statistics) | 1.05 | 0.11 |
| oracle (labels) | 1.00 | 0.00 |
| Human target | MEP 0.80 [0.31, 1.67] | ownership 0.29 [0.08, 0.44]; disownership 0.13 [−0.13, 0.30] |

- `a` falls inside the MEP interval and `f` inside the ownership interval, for v1 and v1_clip. v1's `f` is
  graded (UL 0.23 against FB 0.62), closer to the human ownership ratio than the oracle's all-or-none label.
- The low-level variant also fits (`f` 0.11, inside both questionnaire intervals). As on the MEPs, these displays
  do not separate a body account from a visual one.

## 9.3 Does ownership mediate the MEP effect?

The paper reports that ownership and disownership mediate the display effect on MEPs. Two tests that use the
participant, not the trial, as the unit do not support this.

1. **A questionnaire-gated model fails the MEPs.** Each virtual participant gets the gate of one real
   participant: their Q1 (or disownership) score for the display, anchored so that the group means of DH and FB
   map to 0 and 1. Under the human noise and the like-for-like scoring of Section 8.4, it reproduces 1.44 of the
   4 real MEP effects (disownership gate: 0.60), against 3.70 for v1 in the same run. Its MEP ratio is 0.32
   (disownership gate 0.25), at or below the lower edge of the human interval [0.31, 1.67]: it predicts much
   less facilitation for the upper limb than the participants showed.
2. **Individual ownership does not predict individual facilitation.** Across participants, the difference
   in Q1 between displays barely tracks the difference in facilitation (FB − UL r = +0.06, FB − DH +0.18).
   Within participants (participant fixed effects, display controlled), the Q1 slope is +0.022 z per point
   [−0.057, 0.094]; for disownership +0.069 [−0.052, 0.181]. The facilitation is reliable enough to show a
   link if one existed (split-half reliability 0.68–0.85). The single nominal correlation (ownership in UL,
   r = −0.45, p = 0.011) has the wrong sign and does not survive correction over 9 tests.

This individual-level test has little power. Even if the Q1-gated model were true, the expected FB − UL
correlation would be only +0.12 (95% range −0.22 to 0.45), so absence of coupling is weak evidence on its own.
Test 1 is the decisive one.

With trials as units, the same regression of the movement effect on Q1 gives z = 2.6 (5,426 trials). With
participant × display means it gives z = 1.7 (n.s.). The paper's mediation (z = 9.63 for Q1; its exact
specification is not reproduced here) appears to treat each block's trials as independent observations of one
questionnaire score, the same pseudo-replication behind the false positives of Section 8.2.

## 9.4 What this adds

The model accounts for both human measures with two learned signals: attachment drives motor facilitation, and
full-body evidence tracks the reported ownership. That fits the data better than one ownership signal for both.
It also makes a prediction for any new experiment: displays that change full-body context while keeping the
hand attached (FB vs UL) should change ratings but not MEPs.

# 10 Foveated encoding and the matched controls

A high-resolution view of the hand does not let the STDP layer tell a connected hand from a disconnected one.
The information is in the features, but the paper's displays never teach it. Learning it from one control pair
and testing on the other works for a linear readout in one direction, not for the STDP layer.

## 10.1 Design

The design, the primary variant and the success criterion were written down and hashed before any result
(`fovea/DESIGN.md`). The fovea is Emre's hand-centred view (his baselines Addendum A,
`output/handview/features.npz`): one square window per source, centred on the hand box, the same for every
display and both frames, so its position says nothing about the display. Side = 1.5, 2 or 3 × the hand box;
at 1.5 and 2 the FB and UL views are pixel-identical. The STDP layer, its training and labels are v1's; each
input block gets its own 8-component PCA and whitening. Primary: **FP2**, the s = 2 crop plus the whole scene.
It passes if both control differences are above 0 (95% interval excluding 0) and the paper displays are kept
(held-out AUC ≥ 0.95, ≥ 3.5 of the 4 human effects like-for-like).

## 10.2 Result: the controls still fail

Table 13. Foveated variants (32 participants; noise-free gated-circuit differences, hierarchical bootstrap).

| Variant | Held-out AUC | Stub − gap stub | Arm − hand window | Human effects (of 4) |
|---|---|---|---|---|
| v1 (whole scene) | 1.000 | −0.03 [−0.11, 0.04] | −0.01 [−0.12, 0.10] | 3.88 |
| **FP2 (primary)** | 0.963 | **−0.18 [−0.30, −0.05]** | +0.04 [−0.01, 0.10] | 3.86 |
| F1.5 (crop alone) | 0.963 | +0.06 [−0.04, 0.17] | −0.00 [−0.05, 0.04] | 3.54 |
| F2 (crop alone) | 0.965 | −0.10 [−0.18, −0.03] | −0.03 [−0.09, 0.02] | 3.64 |
| F3 (crop alone) | 0.973 | +0.01 [−0.06, 0.07] | +0.02 [−0.07, 0.10] | 3.72 |
| FP1.5 | 0.972 | −0.01 [−0.14, 0.12] | −0.01 [−0.05, 0.03] | 3.76 |
| FP3 | 0.969 | −0.07 [−0.17, 0.03] | −0.01 [−0.10, 0.10] | 3.78 |
| FP2, OpenCLIP | 0.994 | −0.09 [−0.24, 0.07] | +0.02 [−0.06, 0.11] | 3.84 |
| FP2, low-level | 0.984 | −0.04 [−0.11, 0.03] | −0.01 [−0.09, 0.07] | 3.72 |

FP2 keeps the paper displays but fails both pairs: the gap stub is read as *more* attached than the connected
stub, and the windows do not differ. No sensitivity variant passes either.

![Matched control differences for the foveated variants (blue) and for the cross-pair transfer of Section 10.4 (orange), mean and 95% interval.](fig6_fovea.png){width=95%}

## 10.3 Why: the training displays, not the learner

Two linear probes, added after the result as a diagnostic (logistic regression, leave one source out):

- **The information is there.** Trained on a control pair itself, a probe separates stub from gap stub, and arm
  window from hand window, perfectly (held-out AUC 1.000), from the hand crop and even from the whole scene.
- **The paper's displays do not teach it, to any learner.** Trained on the paper's attached-vs-detached task, the
  same probe rates stub and gap stub both as detached (0.01 and 0.01). On the windows it follows visible arm
  (0.81 vs 0.70 with the crop).

In the three displays, attachment always comes with scene context (desk vs black) and the amount of arm. No
display varies connection while the rest stays fixed, so nothing in the training set separates connection from
those cues. This holds for any learner trained on them, supervised or not, at any resolution. Emre's H2 passes
the controls because connection is computed by its rule, not learned.

## 10.4 A partial fix: learn connection from one pair, test on the other

The only way to learn connection is to train on images where it varies. To avoid testing on what was trained,
the readout is trained on the paper displays plus one control pair, labelled by physical connection, and tested
on the other pair, never seen (declared in `DESIGN.md` before running).

Table 14. Difference on the untrained pair (held-out source, 32 participants).

| Learner | Input | Trained on | Tested on | Difference [95% CI] |
|---|---|---|---|---|
| STDP | whole scene | stub pair | windows | +0.07 [−0.03, 0.19] |
| STDP | FP2 | stub pair | windows | +0.05 [−0.01, 0.12] |
| STDP | whole scene | window pair | stub pair | −0.06 [−0.16, 0.04] |
| STDP | FP2 | window pair | stub pair | +0.02 [−0.10, 0.15] |
| Linear probe | whole scene | stub pair | windows | **+0.10 [0.04, 0.15]** |
| Linear probe | FP2 | stub pair | windows | **+0.15 [0.08, 0.22]** |
| Linear probe | whole scene | window pair | stub pair | +0.00 [0.00, 0.00] |
| Linear probe | FP2 | window pair | stub pair | +0.01 [0.00, 0.02] |

- A linear readout trained on stub vs gap stub transfers to the windows, more strongly with the hand crop.
  Trained on the windows, it does not transfer to the stub pair: the window pair also differs in visible arm, so
  that is what it learns.
- The STDP layer learns the pair it is trained on (+0.32) but transfers in neither direction. Its code (one
  winner among 300 neurons, labelled by win counts) keeps too little of the relevant variation.
- Every run keeps the paper pattern (detached-hand ratio S1 between −0.03 and 0.07).

The labels here encode connection, which is H2's quantity learned from examples instead of computed by a rule.
This is a middle ground between H2 and H2-learned, not an unsupervised discovery of attachment.

# 11 Discussion and open questions

The STDP model is a working unsupervised counterpart to Emre's H2-learned. On the same frozen features it
reaches the same verdicts and fails the same test.

1. **The two projects agree on the paper's displays.** Any front end that separates DH from FB / UL reproduces
   the human pattern, including 4 low-level image statistics. Emre reaches the same conclusion for his
   visible-area and salience models.
2. **The controls are the only discriminating test.** Neither STDP nor his learned estimate gets attachment
   from the images alone; a hand-specified continuity measure does.
3. **This strengthens his caveat.** H2-learned is one learning rule; STDP is a second, unsupervised one that
   fails the same way. Learning attachment without labels from these images has not been shown.
4. **The context signal is still needed.** Without a working one (v0), the detached-hand ratio rises to 0.71
   and S1 fails, as for his ungated network.
5. **The human target is smaller than the paper's tables suggest.** Under a test that is calibrated for the
   paper's own noise, 4 of the 18 Fig. 2 / Table 3 effects hold. Models should be scored against those, with
   the same test, and the paper's ADM and static display verdicts should not be used as targets.
6. **Ownership ratings and motor facilitation dissociate.** The upper limb is rated almost like the detached
   hand but facilitates like the full body. In the model, these are two readouts of the same learned layer;
   the paper's mediation result likely rests on trial-level pseudo-replication.
7. **Connection cannot be learned from the paper's displays.** They confound it with scene context and visible
   arm. Learning it needs images where only connection varies, and then the labels carry H2's quantity.
   Under those conditions a linear readout generalises across one pair of manipulations; the STDP code does not.

Open questions for the supervisor:

- Should the controls enter my scoring as a declared test? They are exploratory for Emre and post hoc here.
- Is a connectivity feature (a wrist-region patch, or segmentation-based continuity) acceptable as STDP input,
  or does it build the answer in, as H2 does?
- Should the paired-test verdicts of Section 8.3 replace the paper's verdicts as the human target in both
  projects? Emre's human target already uses participants as the unit, so his project may agree.
- Is the static-attachment mismatch (Section 8.5) worth a third circuit, with the static weight as a declared
  parameter, or is it too weak an estimate to model?
- Reporting in Emre's spike units needs his trained networks and readouts, which are not in the share.
- Is training on connection-labelled control images acceptable for the comparison model, given that it moves it
  towards H2? If so, the STDP layer needs a richer code (more neurons, or a linear readout of its spike
  counts) before it can transfer, and more varied connection images than the two control pairs.
- Emre's spec lists "questionnaire scores separate full body from the other two displays" as a human fact.
  Should his models also report a second readout against the ratings, as `f` does here?

# 12 Limitations

- My readouts are a noise-free gated-circuit rate, not Emre's spiking network; magnitudes are not comparable.
- My P3 counts participants (32), his counts initialisations; my S3(a) reference is a low-level STDP
  variant, his a refitted visible-area gate.
- The comparison with Emre uses his published tables; his per-instance results are not in the share, so no
  paired test between the two projects was possible.
- The control pairs have no human data in either project.
- The noise calibration leaves out the skew of the human ln-MEPs (a longer lower tail), and trial-level
  FDI–ADM correlation is only estimated. The deposit has no trial order, so drift within a block is
  folded into the trial noise.
- g and s are set from the human full-body effects; the strict gate (Section 8.5) was tested after the
  results, and is labelled post hoc.
- The questionnaire comparison (Section 9) uses one rating per display and participant, and the readout `f`
  was trained on the full-body label, so its graded value for the upper limb is the learned part. Virtual
  participants are matched to real ones by ID order only.
- The foveated runs reuse Emre's hand-centred views (one window per source); a window placed per image or
  several fixations were not tried. The cross-pair transfer uses only two control pairs, so "connection" is
  learned from one manipulation and tested on one other.

# Files and sources

- Emre's repository: <https://github.com/emrecandir9/TRDP>, commit `9468224` (12 Nov 2026); local clone
  `TRDP_index/TRDP_latest`. Results in `docs/evaluation/` (`tables.md`, `controls_all_models_exploratory.md`);
  criteria in `docs/analysis-spec.md` §5.2.
- Frozen features: `TRDP_index/TRDP/output/features/features.npz` (sha256 `7156…276aec`; manifest hash
  matches `config/freeze.json`).
- Index port: `snn-code/replication_index/` — `e1_index.py`, `e2_index.py`, `e3_index.py`,
  `controls_index.py`, `score_emre_criteria.py`; noise calibration `calibrate_noise.py`, `check_noise.py`,
  `e4_human_noise.py`, `score_paired.py`, `e3_index.py --noise human`; questionnaire `q_target.py`;
  outputs in `out/`. Foveated encoding: `replication_index/fovea/` (`DESIGN.md` and its hashes, `e1_fovea.py`,
  `eval_fovea.py`, `probe_fovea.py`, `transfer_fovea.py`; results in `fovea/out/`). Hand-centred views:
  `TRDP_index/TRDP/output/handview/` (Emre, baselines Addendum A).
- Human trials: the authors' OSF deposit, <https://osf.io/473wg/?view_only=c89faf2295bd4178a0446fab4027c1a5> (`MEPs_amplitude.csv`,
  `Embodiment_Quesionnaire.csv`); local copy `TRDP_index/osf_deposit/`.
- Thumb replication: `snn-code/replication/out/`; report `snn-code/replication/report/report.pdf`.
- This report: `TRDP_index/report/` (`report.md`, `figures.py`).
- Matamala-Gomez, M., Frisco, F. et al. (2025). *Scientific Reports*, 15, 13364.
