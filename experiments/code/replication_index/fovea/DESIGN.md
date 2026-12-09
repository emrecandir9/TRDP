# Foveated front end for the STDP attachment layer: design

Written 19 Nov 2026, **before any foveated result was computed**. Exploratory: it follows the matched-control
failure of v1 (report Section 5), so it is post hoc with respect to that result. Nothing below is changed after
the first run; any later change gets a dated line at the end.

## Question

Can the unsupervised STDP attachment layer distinguish a hand that is connected to the arm from one that is
not, when it sees a high-resolution view of the hand region (fovea) besides the whole scene (periphery)? v1
(whole scene only) cannot: stub − gap stub and arm window − hand window are both near 0.

## Inputs (no new extraction)

- **Fovea**: Emre's hand-centred views (`TRDP_index/TRDP/output/handview/features.npz`, sha256 324d98ec…;
  `analysis/handview.py`, his baselines Addendum A). One square window per source, centred on the source's
  `used_hand_box`, side = s × the box's longer side, the **same window for every display and both frames**, so
  window placement carries no information about the display. s ∈ {1.5, 2, 3}. DINOv2 ViT-L/14 CLS at 224 px.
- **Periphery**: the whole-scene DINOv2 CLS that v1 uses (`output/features/features.npz`).
- `hand_only` has no hand-centred view; it is never trained on and is left out of every foveated result.

## Variants

All use v1's STDP layer unchanged (300 excitatory neurons, same constants, same training rule, attachment
labels FB/UL = 1, DH silhouette = 0, paper displays of the 19 training sources only, PCA and whitening fitted
on training rows). Two-block inputs: each block gets its own PCA (8 components) and whitening, then the blocks
are concatenated before the GRF latency code.

| Name | Input | Role |
|---|---|---|
| **FP2** | fovea s = 2 (8 PCs) + periphery (8 PCs) | **Primary** |
| F1.5, F2, F3 | fovea alone, 8 PCs | Sensitivity: fovea size, no periphery |
| FP1.5, FP3 | fovea s = 1.5 or 3 + periphery | Sensitivity: fovea size |
| FP2_clip | as FP2 with OpenCLIP for both blocks | Sensitivity: encoder |
| FP2_low | 4 low-level statistics of the s = 2 crop + of the whole scene | Low-level control |

s = 2 is primary because it is the middle scale: at s = 1.5 and 2 the FB and UL views are pixel-identical
(Emre's check), at s = 3 they differ. The movement layer `m` is v1's, unchanged.

## Measures

1. E1-style: held-out attachment AUC on the paper displays, mean `a` per display, 20 leave-one-source-out
   folds × 2 seeds.
2. Participants: 32 virtual participants as v1 (same source assignment and seeds), `a` from the variant.
3. Controls: noise-free gated-circuit Δ per display (controls_index readout); the two matched differences with
   a 95% hierarchical bootstrap (sources, then participants).
4. Like-for-like on the paper displays: human noise, g = 0.465, paired test, against the human paired
   verdicts (score_paired), effects of 4 and nulls of 14.

## Success criterion (FP2)

FP2 **passes the controls** if both stub − gap stub and arm window − hand window are > 0 with their 95%
interval excluding 0, **and** it keeps the paper displays: held-out AUC ≥ 0.95 and ≥ 3.5 of the 4 human
effects like-for-like. As an S3(a) analogue it should also exceed FP2_low on both pairs (paired interval
excluding 0). Any other outcome is reported as a fail or a partial result, per pair. The sensitivity
variants are reported whatever they show and do not replace the primary.

## Change log

- 19 Nov 2026, after eval_fovea.py: result recorded in out/eval_fovea.json (FP2 fails: stub − gap stub −0.18
  [−0.30, −0.05], arm − hand +0.04 [−0.01, 0.10]; paper displays kept). Added probe_fovea.py, a diagnostic
  that is not part of the success criterion: linear probes trained on each control pair (is connection in the
  features?) and on the paper displays (does any learner trained on them pick it up?).
- 19 Nov 2026, before running it: follow-up F2, cross-pair transfer (transfer_fovea.py). Training rows = the
  paper displays plus ONE control pair of the 19 training sources, labelled by physical connection (connected:
  FB, UL, hand_stub or window_arm; not connected: DH silhouette, hand_gap_stub or window_hand). Test: the OTHER
  pair on the held-out source, never seen in training. Both directions, front ends v1 (scene, 8 PCs) and FP2,
  STDP layer (32 participants, seed k, m from v1) and a logistic probe on the same inputs. Criterion: the
  untrained pair's gated-circuit difference > 0 with its 95% hierarchical-bootstrap interval excluding 0, and
  the paper displays kept (held-out AUC >= 0.95). Labels encode connection of the image, i.e. H2's quantity
  learned from examples instead of computed by a rule; this is stated wherever the result is reported.
