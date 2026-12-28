# Model method: trial simulator, inputs and pre-declared choices

Code: [`model/trials.py`](../model/trials.py) (trial simulator), [`model/bank.py`](../model/bank.py)
(frozen-encoder inputs); tests in [`tests/test_trials.py`](../tests/test_trials.py). Implements
the parts of the [analysis spec](analysis-spec.md) §2, §5.1 and §6.3–6.4 that define what a model
instance sees, and fixes the details the spec and the paper leave open.

**Status: started as a draft on 24 October 2026 and extended since (last change 28 December 2026; change log at the end).** Sections 1–4 are fixed and were written before any training; the
training is recorded in §6.16 onwards and the held-out evaluation in §6.26. Section 5 (encoder) was decided on 24 October 2026
(option A, spec amendment). Section 6 fixes the network before any training; section 7 records
the H2 context pathway and the S3 amendment; section 8 is a validation of all methods. Later changes go
to the change log at the end.

## 1. What the paper and the frozen spec fix

From the paper's Methods (Matamala-Gomez et al., 2025, "VR action observation task"), as
already transcribed into spec §2:

| Element | Paper | Model |
| --- | --- | --- |
| Blocks | One per display; order counterbalanced across participants | One per display; six orders cycled across instances |
| Familiarisation | Static stimulus for one minute before each block | 60 s of a static frame of the held-out source |
| Trials | 60 per block, 30 static and 30 movement, randomised | Same, randomised per block and instance |
| Trial timing | Static hand for 2,250–3,250 ms (jittered), then a second frame for 750 ms | Same; jitter uniform in integer ms |
| Second frame | Movement trials: abducted index; static trials: the static hand again | Same frame pairs, same family within a trial |
| Probe | TMS 250 ms after second-frame onset, 120% of resting threshold | Probe current 250 ms after onset, 120% of the model threshold (spec §6.4) |
| Fixation | Fixation-cross trials, 20 at the start and 20 at the end of the session | 20 black-display trials at start and end (spec §2: black image) |
| Task | Count the finger movements | Auxiliary training task: detect or count movements (spec §6.3) |

## 2. Rules for details neither specifies

Each rule below is an assumption, chosen to be neutral, and is tested in `tests/test_trials.py`.

| Detail | Rule | Reason |
| --- | --- | --- |
| Gap between trials | None: the next trial's static frame follows the second frame directly | The paper says each trial *started* with the static hand and describes no interval; after a movement trial the finger therefore returns at the start of the next trial, at least 2,250 ms before its probe |
| Fixation-trial timing | Same as task trials (first period 2,250–3,250 ms, second 750 ms, probe at 250 ms), black throughout | Not reported; same timing gives the threshold and drift checks the same probe context |
| Breaks between blocks | Not modelled; network state is carried through the whole session | Questionnaires were filled between blocks; with membrane and synaptic constants of 2–40 ms (spec §6.3), the 60-s familiarisation removes any carry-over from the previous block |
| Images per trial | Spec §5.1: the held-out source's 24 appearance variants are the trials. Per block and trial type, each variant once in random order, then 6 more without repeats (each variant 1–2 times) | Uses every variant, balances static and movement trials |
| Familiarisation image | Static frame of one variant drawn at random per block | The paper used one photograph per display |
| Instance and block order | Instance = (held-out source, initialisation). Order index = (source rank + initialisation) mod 6, over the six permutations in lexicographic order | Every source meets every order across its 10 initialisations, and every initialisation uses every order across sources. The naive `instance mod 6` would give each source only three orders |
| Rectangle sensitivity | Same random stream as the primary session; only the detached-hand images differ | Paired comparison: any difference is caused by the display alone |
| Control sessions | Separate sessions, one block per control display (six), same block structure; orders from a Williams square (first-order carry-over balanced) indexed as above | The controls have no human data; a balanced order prevents systematic carry-over |
| Random streams | `SeedSequence([20261022, source, initialisation, session kind])`; one noise stream per session, `SeedSequence([20261022, source, initialisation, salt])`, shared by every model run on that session; the probe and no-probe branches of a trial share their noise (spec §6.4). The per-trial `noise_seed` the simulator records is not used | Reproducible, independent across instances |

Resulting sessions: the primary session lasts 15.8 simulated minutes (220 trials, about 145
distinct images); a control session lasts 29.3 minutes (400 trials).

**Training sequences (spec §6.3).** `training_session` builds full-body trials only, from
training sources only, with the same timing, half of them movement trials. Probes are never used
in training, and MEP values are never a target.

## 3. Inputs

- Frames are static, so each frame's encoder output is computed once (the Gate 1 features,
  `output/features/`, hash-checked on load) and held constant while the frame is displayed. The
  network supplies all temporal dynamics.
- The black fixation display is presented as rest: no visual stimulus current (§6.8). Its encoded
  features (`output/features_extra/black.npz`) lie far outside the training images and are kept for
  reference only.
- **Standardisation is fitted on the training sources' full-body images only** and applied
  unchanged to every display. Full body is the only display seen in training (spec §6.3), and no
  statistic of the held-out source or of a test display enters preprocessing (spec §6.3, §7.1).
  Detached-hand and control features therefore arrive in a distribution the network has not
  seen, which is part of the test.

## 4. What the simulator guarantees (tests)

Counts per block and session; timing bounds; probe 250 ms after onset and the readout window
(0–55 ms) inside the second frame; contiguous timeline without gaps; correct frame pairs;
every variant used, none from another source; order balance (all six orders per source and per
initialisation; Williams carry-over balance for 3, 4 and 6 displays); determinism; pairing of the
rectangle sensitivity session; time grids at 1 and 0.5 ms; training sequences limited to
full-body, training-source images; feature-bank look-ups on the real features.

## 5. Encoder: decided 24 October 2026 (option A)

**Decision.** The project owner approved option A on 24 October 2026: OpenCLIP ViT-bigG-14 is the
primary encoder, the DINOv2 summary token and mean patch token are robustness encoders, and the
decision rule requires P1 in the same direction with both. Recorded as a spec amendment (§5.2,
§10) and in `config/analysis.json` (`model`). The proposal is kept below as written.

### Proposal as written

Spec §6.3 requires a frozen image encoder but does not name one. The choice is being made
**after** the Gate 1 results are known, so it could be biased, deliberately or not, towards an
encoder that happens to favour H2. For example, the DINOv2 summary token was the only encoder
whose full-body decoding axis showed no reversed context effect (transfer gain, [baselines](baselines.md) R4).

**Proposal (recommended):**

1. **Primary encoder: OpenCLIP ViT-bigG-14**, the encoder whose baselines are *least*
   favourable to H2. It has the most negative normalised C and transfer-gain C of the encoders,
   and its attachment decoder transfers between matched pairs below chance. Choosing the hardest
   case means the choice cannot have helped the hypothesis (a severe test).
2. **Robustness encoders: DINOv2 summary token and DINOv2 mean patch token.** The identical
   pipeline, initialisations and evaluation run on each; every result is reported for all three.
3. **Amended decision rule (spec §5.2):** "reproduces the robust human pattern" requires the
   existing criteria for the primary encoder **and** P1 in the same direction for both robustness
   encoders. If P1 holds for some encoders only, the result is reported as encoder-dependent.

Alternatives: (B) DINOv2 summary token as primary, on a priori grounds (self-supervised,
purely visual, no language supervision), with the same robustness requirement; (C) all three
co-primary. Option A is recommended because it is the only choice that is demonstrably not
favourable to the hypothesis. Whichever is chosen is entered in the spec's amendment log, with
`config/analysis.json` updated, before any network is trained.

## 6. Network (fixed 24 October 2026, before any training)

Code: [`model/network.py`](../model/network.py), [`model/train.py`](../model/train.py). All values
below are initial constants (spec §6.3). They may be changed only on the basis of the health
criteria (§6.5) and the auxiliary task, evaluated on **training sources** (grouped inner folds,
spec §7.1), and every change goes to the change log.

**Development rule.** Until the held-out evaluation is opened (spec §8; directly after the 11 November 2026 freeze), no
context contrast, ratio or MEP-analogue summary is computed on a held-out source. Development
diagnostics use training sources only, and H2's gate fit (§6.6) uses training sources only.

### 6.1 Architecture (shared by H0, H1 and H2)

| Part | Definition |
| --- | --- |
| Input | Standardised encoder vector of the displayed image (§3), constant within a frame; D = 1,280 (OpenCLIP) or 1,024 (DINOv2) |
| Visual layer V | 256 current-based leaky integrate-and-fire neurons (snnTorch `Synaptic`): `I ← αI + s(W_in x + b_V + σξ)`, `U ← βU + I − θS`, `S = H(U − θ)`, θ = 1, reset by subtraction, α = exp(−1/τ_syn), β = exp(−1/τ_mem), τ_syn = 5 ms, τ_mem = 20 ms, Δt = 1 ms. **Units:** s = (1 − α)(1 − β), so a constant input x settles at membrane potential x; initial b_V = 0.8 (below threshold), W_in ~ N(0, 0.5²/D) |
| Motor layer M | Two populations of 64 neurons each, FDI- and ADM-associated, same neuron model; input `s(g · w_p · S_V + b_p + σξ) + P(t)` for population p. **Each population is a homogeneous pool** (amended 24 Oct 2026, §6.10; was a separate weight row and bias per neuron): its neurons share one visuomotor weight vector w_p (initial N(0, 1/256)) and one bias b_p (initial 0.6, below threshold) and differ only by their independent noise, so the pool's firing and its excitability change together |
| Gate g | Multiplies the visuomotor input; defined per hypothesis (§6.6); never a function of a condition label |
| Noise | Independent Gaussian input noise in both layers, σ set so that the membrane potential fluctuates with SD 0.1 θ at rest (derived analytically, checked in a test); the matched no-probe twin shares it exactly |
| Probe P(t) | Raw (unscaled) current of amplitude A injected into every motor neuron for 1 ms at the probe time |
| Recurrent variant | Adds recurrent weights within V (built after the feedforward model passes §6.5) |
| Non-spiking twin | Same sizes, inputs, gate and training; each unit is a leaky integrator (τ_mem) with a softplus output rate instead of spikes (replaced on 25 October 2026 by a tabulated firing rate, §6.14) |

### 6.2 Auxiliary training (spec §6.3)

- **Data:** full-body trials of the training sources only (`trials.training_session`), half of
  them movement trials. **Each network trains on 18 sources:** the fold's held-out source and one inner
  source (the next source, cyclically) are left out; the inner source serves the health check (§6.5) and
  is, like the held-out source, never trained on. Standardisation and H1's mean salience use the same 18.
  The fit of c and the learned pathways use the fold's 19 non-held-out sources (the 18 and the inner one). Upper-limb, detached-hand and control images are never used in training.
- **Window:** each training trial is simulated from rest for the last 300 ms of its first frame
  and the first 350 ms of its second frame; the first 300 ms let the network settle.
- **Objective:** detect the index movement from the FDI population. With `n_FDI` the FDI
  population's mean spike count 50–300 ms after second-frame onset, the logit is `κ(n_FDI − n₀)`
  (κ, n₀ trainable readout scalars) and the loss is binary cross-entropy against
  movement/static. MEP analogues are never a training target.
- **Regularisers:** visual neurons kept between 2 and 40 Hz (hinge on the mean rate); **in every
  trial**, each motor population held near 1 Hz on static second frames and at rest (quadratic,
  weight 1/5 per Hz²; eight no-stimulus rest trials run in every batch), and **below 3 Hz on movement
  frames** (hinge, same weight). Amended 24 October 2026 before any evaluation: first (§6.10) from 5 Hz
  on static frames with weight 1/50, no rest trials and no limit on movement frames, to limits on
  the batch mean (5 Hz on movement frames); then (§6.12) to per-trial limits, rest 1 Hz and 3 Hz on
  movement frames, because the batch-mean limit let single sources reach 9 Hz and a 2–4 Hz range left
  too little margin for unseen sources. The ADM population is held at the
  same rate in movement and static frames. **This builds in muscle specificity** (FDI learns the index
  movement, ADM does not), as the associative account predicts for index-movement training; ADM
  results are therefore exploratory, as in spec §5.2.
- **Observation without execution (§6.10).** The paper excluded every trial with background EMG
  in the 100 ms before the pulse, so its MEPs were recorded with the hand at rest. Observation
  modulates corticospinal neurons without producing muscle activity (Kraskov et al., 2009;
  Vigneswaran et al., 2013), and MEP facilitation during observation is a change of excitability at
  rest (Fadiga et al., 1995). The model's motor populations stand for that corticospinal output, so
  observing a movement may raise their firing only slightly. The limit also keeps the readout valid:
  the probe response of this population grows with excitability only near rest (§6.10).
- **Optimiser:** Adam, learning rate 10⁻³, batch 32 trials, 3,000 updates; surrogate gradient
  fast sigmoid (snnTorch default, slope 25); weights initialised from a seed per
  initialisation (10 per configuration, spec §5.1).

### 6.3 Probe, threshold and readout (spec §6.4)

- **Readout:** for each probe, the FDI (and ADM) population spike count 0–55 ms after the probe
  (the human window's length; it starts at the probe because the model has no conduction delay, §6.9),
  minus the same count in the matched no-probe twin. The twin is computed by branching from the
  identical network state at the probe time with the identical noise stream, so the difference is
  caused by the probe alone. The session then continues from the no-probe branch.
- **Resting threshold:** on the fixation display, presented as rest (§6.8), the smallest A for which the FDI
  response is at least 6 spikes (≈ 10% of the population) on at least 50% of 40 trials, found by
  bisection over A in [0, A_max] with 14 halvings (an adaptive staircase). The task probe is
  1.2 × threshold, as in the paper.
- **Single-trial readouts** of the task trials are trimmed as in the paper (readouts beyond ± 2 SD
  of their cell mean removed within each instance, cell = display × trial type × population),
  then z-normalised within each instance over both populations (the paper's per-participant
  normalisation; the deposited MEPs contain task trials only, 360 per participant) and passed to
  the human-target contrast code. Untrimmed readouts are a sensitivity analysis (amended 24
  October 2026, before any evaluation: the paper's trimming had not been mirrored). Fixation
  trials serve the threshold and drift checks only.
- **Readout range rule (amended 24 October 2026, before any evaluation).** The readout measures
  excitability only while the motor population is near rest (§6.10); a display that drives it
  harder would show a smaller probe response for a reason unrelated to the hypothesis, and could
  imitate the human pattern. For every model and display, the mean rate of each motor population in
  the 100 ms before the probe is reported per trial type. If it exceeds the network's validated
  readout range (the pre-probe rate at which its excitability curve peaks, §6.5, §6.12; a fixed 6 Hz,
  then 5 Hz, until the §6.12 amendments) for a display, every contrast involving that display is reported as
  **outside the validated readout range**, and a criterion that depends on it is not counted as
  met, whichever way it comes out.

### 6.4 Evaluation simulation

Each instance runs its full session (§2) at Δt = 1 ms with plasticity frozen; probes on every
task and fixation trial. Instances are simulated in parallel on the GPU. The same session is run
for the primary displays, the paired rectangle sensitivity and the controls.

**Memory of the feedforward network.** Its only state is the synaptic and membrane variables
(τ ≤ 20 ms), so its state at the probe, 250 ms after the second frame starts, depends on that
frame alone (residual influence of earlier frames < e⁻¹² ≈ 6 × 10⁻⁶). Trial jitter, familiarisation, block order and
carry-over therefore cannot affect it; they are kept for fidelity and matter only for the
recurrent variant. A simulation that starts each trial from rest 300 ms before its second frame is
equivalent up to that residual and may be used for the feedforward network if the first instance
shows identical cell means within simulation noise. The "final frame only vs sequence" ablation
(next-phase plan W7) is null by construction for the feedforward network.

### 6.5 Health criteria (Gate 2, spec §8), on training sources

| Criterion | Requirement |
| --- | --- |
| Visual activity | ≤ 10% silent neurons (no spike over all inner-source trials), ≤ 5% above 200 Hz |
| Motor rest | Mean rate of each motor population on fixation 0.5–20 Hz (amended 24 Oct 2026 from 1–20 Hz with the lower rest target, §6.10) |
| Task | Movement detection on full-body trials of an inner held-out training source: AUC of the FDI count, movement vs static, ≥ 0.9 (amended 24 Oct 2026, §6.10: was accuracy ≥ 0.9 with the trained threshold; accuracy is still reported) |
| Threshold | Found inside (0, A_max); probe dose-response monotone (Spearman ≥ 0.9 over 10 amplitudes, 0.5–2 × threshold) |
| Readouts | Not silent (mean task response > 0) and not saturated (no response ≥ 90% of the population) |
| **Readout facilitation** (added 24 Oct 2026, §6.10) | On full-body trials of the inner source, the FDI probe response at the task probe is larger on movement than on static trials (95% interval of the paired difference above 0). This checks that the readout measures the trained motor response; it uses the training display only and no context information |
| **Background activity** (added) | Each motor population's rate in the 100 ms before the probe within the network's validated readout range: at most the pre-probe rate at which its own excitability curve peaks (§6.12; was a fixed 6 Hz, then 5 Hz) on static and movement full-body trials of the inner source (the model's analogue of the paper's background-EMG exclusion) |
| **Readout peak found** (added 26 Oct 2026, §6.17) | The excitability curve's peak lies inside the tested sweep (extra current 0–0.6), so the readout range is a measured peak, not the end of the test |
| **Excitability range** (added) | At rest, raising the FDI population's excitability with a constant current raises its probe response monotonically up to the curve's peak (the validated readout range) (Spearman ≥ 0.9) |
| Distinct predictions | H0, H1 and H2 make different control predictions (spec §8) |

### 6.6 Hypotheses (spec §6.2)

- **H0, no context:** the visual input is the hand-only image of the same family and frame (the
  Gate 1 `hand_only` features), identical in every display; g = 1. Its context effect is 0 by
  construction. Its standardisation is fitted on the training sources' hand-only images, its only
  input (amended 24 October 2026; §3 describes the display models).
- **H1, salience:** display features; g = 1 + s/s̄, where s is the 64 × 64 luminance distance
  between the displayed frame and the trial's first frame (0 for first frames and static second
  frames) and s̄ its mean over training full-body movement frames. No parameter is fitted.
- **H2, attachment gate:** display features; g = c + (1 − c)·a, with a the forearm continuity of
  the display (§7, `model/context.py`) and one parameter c fitted to the human ratio
  Δ(DH, FDI)/Δ(FB, FDI) = −0.10 on training sources only.
- **Ungated network (comparison, added 24 October 2026 before any evaluation):** H2's trained
  network with g = 1 on every display. It costs no training (H2 and the ungated network share it) and is the
  direct test that the gate is necessary: it shows what the learned visuomotor mapping does with
  the display features alone, which Gate 1 found reversed (largest movement signal for the detached
  hand). Spec §1 allows claims about which components are necessary; without this model the
  necessity of the gate would rest on H0 and H1 only, which differ from H2 in their input or gate
  and in their training.
- **Fitting c (declared 24 October 2026, before any fit).** Per outer fold and initialisation, after
  training: full-body and silhouette detached-hand trials of the fold's 19 training sources
  (30 static and 30 movement trials per source and display, every variant used as in §2, task probe,
  trimming and normalisation as in §6.3 within each source) are simulated once with common random
  numbers for every c on the grid {0, 0.05, …, 1}. c is the grid value whose ratio of source-mean
  Δ(DH, FDI) to Δ(FB, FDI) is closest to −0.10; ties go to the smaller c. If Δ(FB, FDI) ≤ 0 on the
  training sources, the fit is undefined and the run fails health (§6.5). The S3(a) visible-area
  model's c is fitted by the identical procedure. The fitted c and the whole ratio curve are
  reported; the held-out source never enters.
- **Training per hypothesis.** Each hypothesis is trained with its own input and gate on full-body
  training trials: H0 on hand-only features; H1 with its salience gate; H2 with its gate, which is
  1 on every full-body image (a = 1), so H2 and the ungated network share training.
- **Fixation gate.** On the fixation display (rest) H0 and H1 use g = 1 and H2 uses g = c (no
  forearm, a = 0); with no visual stimulus the visual layer is near silent, so the gate there has
  little effect.

### 6.7 First health check (24 October 2026, training sources only)

Spiking network, OpenCLIP, initialisation seed 0; outer held-out source 1 not used at all; inner
check source 2 never trained on; 3,000 updates in 16.5 minutes on `jessica`
(`output/model/health_openclip_snn_fold1_seed0.json`).

| Criterion (§6.5) | Result |
| --- | --- |
| Task accuracy, inner source | 1.00 |
| Visual activity | 18–23 Hz; 0% silent neurons |
| Motor rest (static second frames) | 5.0 Hz |
| ADM movement − static | ≈ 0 (held by the regulariser) |
| Threshold | Found: 0.063 (raw 1-ms current) |
| Dose-response, 0.5–2 × threshold | Monotone, Spearman 1.00 |

Not yet checked: motor rate on the fixation display, saturation of task readouts, the non-spiking
twin and the recurrent variant, and distinct H0–H2 control predictions (needs §7).
**Compute:** at this speed the full design (20 folds × 10 initialisations × hypotheses × 3
encoders × spiking and rate) would need about 1,000 GPU hours if trained one network at a time;
networks are therefore to be trained in parallel batches on the GPU before the full runs.

### 6.8 Corrections from the first health check (24 October 2026, before any evaluation)

- **Fixation as rest.** The encoded black frame lies far outside the training images (mean |z|
  2.9 against 0.8 for full-body images); on it half the visual neurons were silent, 9% fired
  above 200 Hz and the FDI population fired at 45 Hz, against 0 Hz on full-body frames. A
  threshold measured there would calibrate the probe in a state unlike any task display. The
  fixation display is therefore presented as no visual stimulus: the visual layer receives no
  stimulus current, only its noise (`network.rest_drive`). This matches the paper, where the
  resting threshold was measured at rest, and a black frame delivers no light. The encoded black
  frame (`output/features_extra/black.npz`) is kept for reference but not used.
- **Rest rate per population.** The rest regulariser held only the mean of FDI and ADM near 5 Hz,
  so FDI was silent on static frames while ADM fired at 10 Hz; each population is now held near
  5 Hz on static frames.
- **Portable checkpoints.** Saved on the CPU so they load anywhere.

The health check is to be repeated with these corrections before any further step.

### 6.9 Second health check and readout window (24 October 2026)

Same fold, seed and training as §6.7, with the §6.8 corrections, on `jessica` (16.5 minutes).
Every criterion passed except the probe dose-response (Spearman 0.76): responses at 0.5–2 ×
threshold were 8.4, 2.4, 1.5, 5.7, 18, 34, 50, 56, 48, 31 spikes. A millisecond trace showed the
cause: the motor population answers the probe within 1–5 ms in synchronous volleys, and the 5-ms
start of the declared window (taken from the human MEP, which arrives after about 20 ms of
corticospinal conduction) cut through them at amplitude-dependent points. Counted from the probe,
the evoked response grows monotonically. The window was therefore set to 0–55 ms (the human length,
starting at the probe; spec amendment). The network does not depend on the readout, so the saved
network was rechecked without retraining (`train.recheck`):

| Criterion (§6.5) | Result |
| --- | --- |
| Task accuracy, inner source | 1.00 |
| Visual activity | 21–23 Hz; 0% silent neurons |
| FDI / ADM on static frames | 5.0 / 4.9 Hz |
| Motor rest at fixation | FDI 1.6 Hz, ADM 3.2 Hz |
| Threshold | Found: 0.020; response at 1 × threshold 5.9 spikes (criterion 6) |
| Dose-response, 0.5–2 × threshold | 2.5 → 16.3 spikes, monotone (Spearman 1.00) |

A test now requires the evoked response not to fall as the probe grows.

### 6.10 Pre-training validation: the readout and the motor regime (24 October 2026)

Asked to validate every step before the training campaign, the assistant checked whether the
probe readout measures what the trained network does. Every check below uses full-body trials of
training sources (inner source 2 of fold 1) or the fixation display; no other display enters a
probe, a movement contrast or a ratio. To find out whether test displays drive the network far from
its training regime, static-frame activity (no probe, no movement) was also inspected on every
display for training sources 3–20 with the §6.9 network; that inspection showed one display,
`scrambled`, driving the FDI population to 25 Hz on static frames (full body 5 Hz), which motivated
the readout range rule (§6.3).

**Finding 1: the readout did not register the trained response.** In the §6.9 network the FDI
population fired at 26 Hz before the probe on movement trials (99% of its neurons active) and at 5 Hz
on static trials, yet the probe response was the same (9.9 vs 9.4 spikes; difference −0.47, 95%
interval −1.32 to 0.38). Raising the FDI population's excitability step by step at rest showed why:
its probe response grows from 7.8 spikes at 1.6 Hz to a plateau of 13 near 6–9 Hz and falls back to
about 9 spikes at 30–40 Hz. A neuron that already fires is moved forward in time by the probe rather
than recruited, so a population driven hard reads as unexcited. Shorter windows (0–3, 0–5, 0–10,
0–20 ms) behave the same way, so this is not a window effect. (In people, MEPs grow with background
contraction; this decline is a property of the model, which is why it is kept out of its operating
range.) With the declared training, P2 would have failed in every model for a measurement reason, and
a test display that over-drives the network could have imitated the human pattern.

**Change 1: observation without execution** (§6.2): each motor population held near 2 Hz on static
frames and below 5 Hz on movement frames, as the paper's MEPs were taken at rest. Health check
(`output/model/v3/`): FDI 0.7 Hz on static and 4.5 Hz on movement frames, but the probe response
*fell* on movement trials (10.6 → 6.5 spikes; ADM 15.1 → 7.1 although its rate did not change).

**Finding 2: the population was not homogeneous.** Each motor neuron had its own visuomotor weights
and bias. On movement frames the spread of the visual input across FDI neurons grew eightfold (SD
0.028 → 0.216): 12% of neurons fired above 10 Hz while half were silent, and the mean membrane
potential fell (0.715 → 0.663 θ). The network detected the movement with a few neurons and moved the
rest away from threshold, so the population as a whole became less excitable.

**Change 2: homogeneous pools** (§6.1): the neurons of a population share one visuomotor weight
vector and one bias and differ only by their noise. A population then stands for a muscle's
corticospinal pool, its rate and its excitability move together, and the excitability curve above
describes the operating range exactly. Health check (`output/model/v4/`, OpenCLIP seeds 0 and 1,
DINOv2 summary token seed 0): FDI probe response 12.4 → 17.5, 12.3 → 17.1 and 12.8 → 19.0 spikes
from static to movement trials (differences 5.1 [4.1, 6.2], 4.9 [3.8, 5.9], 6.1 [5.0, 7.2]); ADM
changes by −0.6 to +1.0 spikes; pre-probe rates ≤ 4.4 Hz; excitability curve monotone up to 5 Hz.

**Finding 3 and change 3: rest and the task criterion.** At rest the pools fell to 0.2–0.8 Hz
(criterion 0.5–20 Hz), because nothing held the no-stimulus state; eight rest trials per batch now
hold it near 2 Hz too (§6.2), so rest, where the threshold is calibrated, is a baseline and not a
silent state. Detection accuracy on the inner source was 0.95, 0.89 and 0.50 although the FDI count
separated the trial types clearly (DINOv2: 0.22 vs 0.51 spikes per neuron): the trained threshold
had been set on the training sources, whose counts were twice as high (0.47 vs 1.41). Source-level
offsets do not affect the readout, which is z-normalised within each instance, so the task
criterion is now the threshold-free AUC (§6.5).

**Other corrections found in the same review.** The declared visual criterion "≤ 5% above 200 Hz"
was not computed, and "silent" was measured on one training batch; both are now computed over two
variants of every training source. The paper's ± 2 SD trimming had not been mirrored (§6.3). H0's
standardisation was not defined (§6.6). The ungated network was missing as a comparison model, and
c's fitting procedure was not declared (§6.6). §7 stated that a gated network cannot produce a
negative movement effect, which is not true for c > 0; corrected. The README's directory map had no
`model/` entry.

Results of the corrected design: §6.11.

### 6.11 Health check of the corrected design (24 October 2026, training sources only)

Fold 1 (outer source 1 never used), inner source 2, 3,000 updates each, on `jessica`, three to four
networks sharing the GPU (44 minutes each); `output/model/v5/`.

| Criterion (§6.5) | H2, OpenCLIP, seed 0 | H2, OpenCLIP, seed 1 | H2, DINOv2 summary, seed 0 |
| --- | --- | --- | --- |
| Task AUC (accuracy) | 1.00 (1.00) | 1.00 (0.995) | 0.999 (0.50: source offset, §6.10) |
| Visual rate; silent / > 200 Hz neurons | 17 Hz; 0 / 0 | 14 Hz; 0 / 0 | 19 Hz; 0 / 0 |
| Rest (fixation) FDI / ADM | 1.95 / 2.02 Hz | 1.98 / 2.01 Hz | 1.91 / 2.02 Hz |
| Threshold; dose-response Spearman | 0.016; 1.00 | 0.016; 1.00 | 0.017; 1.00 |
| FDI probe response, static → movement | 8.2 → 10.5 | 7.5 → 10.1 | 4.8 → 7.8 |
| **Readout facilitation** [95% CI] | **+2.3 [1.5, 3.1]** | **+2.6 [1.9, 3.4]** | **+3.0 [2.3, 3.7]** |
| ADM, static → movement | 6.6 → 6.6 | 6.5 → 7.4 | 7.0 → 7.6 |
| Highest pre-probe rate (criterion ≤ 6 Hz) | 5.5 Hz (FDI, movement) | 5.1 Hz | 2.2 Hz |
| Excitability curve Spearman up to 5 Hz | 1.00 | 1.00 | 1.00 |
| Saturated responses | 0 | 0 | 0 |
| **All criteria** | **pass** | **pass** | **pass** |

The facilitation is 28–63% of the static response and muscle-specific: ADM changes by 0 to 0.9
spikes. Its size in model units is not compared with the human effect; only signs, contrasts and
scale-free ratios are ([next-phase plan](https://github.com/emrecandir9/TRDP/blob/45267af/docs/next-phase-plan.md) §4.1). 

| Criterion (§6.5) | H2, DINOv2 mean patch, seed 0 | H0, OpenCLIP, seed 0 | H1, OpenCLIP, seed 0 | Non-spiking twin, OpenCLIP, seed 0 |
| --- | --- | --- | --- | --- |
| Task AUC (accuracy) | **0.891** (0.50) | 0.988 (0.57) | 1.00 (0.98) | **0.00** (0.50) |
| Rest FDI / ADM | 1.94 / 2.04 Hz | 1.92 / 2.00 Hz | 1.93 / 2.04 Hz | 4.1 / 5.1 Hz |
| FDI probe response, static → movement | 2.7 → 4.0 | 7.7 → 9.2 | 7.3 → 10.1 | 0.01 → 0.00 |
| Readout facilitation [95% CI] | +1.3 [0.9, 1.8] | +1.5 [0.7, 2.3] | +2.8 [2.1, 3.6] | **−0.01 [−0.01, −0.00]** |
| Highest pre-probe rate | 1.7 Hz | 3.3 Hz | 4.5 Hz | 0.1 Hz |
| **All criteria** | **fails task** (by 0.009) | **pass** | **pass** | **fails task, facilitation, excitability** |

- **DINOv2 mean patch token.** Detection on the inner source just misses the criterion while the
  readout facilitation is clear. This encoder carried the weakest full-body movement signal in Gate 1
  (single-image accuracy 0.57, R4). It is a robustness encoder; its runs carry their own health checks
  in the campaign, and nothing is tuned for it.
- **Non-spiking twin: not usable as built.** Its softplus unit, `softplus(k(U − θ))/k`, gives a large
  output below threshold (about 90 Hz at the initial membrane level, against near silence for the
  spiking neuron), so at initialisation every layer fired at 40–180 Hz. The rate regularisers then
  pushed its motor output to near zero on task frames, the task loss stayed at chance (0.70) and the
  readout carries no signal. The twin needs a rate function matched to the spiking neuron's
  rate–membrane relation (for example the noisy LIF transfer function) before its campaign. It is a
  comparison model and the Gate 2 fallback (spec §8), so it must be repaired before Gate 2, but it does
  not affect the spiking campaign.

**Readiness.** The spiking network passes every health criterion for H2 (two seeds; OpenCLIP and the
DINOv2 summary token), H0 and H1, so their training campaign can start (`model/campaign.py`). Each
run repeats the health check on its own inner source, and failed runs are reported with the failing
criteria (spec §9).

### 6.12 First campaign stopped; per-trial limits (24 October 2026, before any evaluation)

**Campaign start and stop.** The training campaign (H2, OpenCLIP, spiking, on `jessica`'s GPU; H2,
DINOv2 summary token, on its CPUs) was started with the §6.11 settings. Its first three networks
(folds 1–3, seed 0) were checked as they finished:

- Fold 1, seed 0 reproduced the §6.11 health check **bit for bit** (identical training history,
  threshold, facilitation), so training is deterministic on this machine.
- Fold 2 failed two criteria: on its unseen inner source 3 the FDI population fired at 9.0 Hz before
  the probe and the readout facilitation was not detected (+0.46 spikes [−0.39, 1.31]). Per source,
  the fold-1 to fold-3 networks held training sources at 3.7–6.3 Hz on movement trials (single
  variants up to 8.1 Hz) while the batch mean sat at the 5 Hz limit; unseen inner sources ranged from
  2.2 to 9.4 Hz. The readout of these pooled networks grows from 2 to 5.4–5.5 Hz and is flat beyond
  (excitability curves), so the declared 6 Hz background criterion lay past the readout's peak.

Both campaigns were stopped after about an hour; their three finished and four partial networks are
archived in `output/model/campaign_superseded_batch_mean_cap/` and are not used.

**Change.** The motor limits apply to every trial, as the paper excluded background EMG trial by
trial, and the background criterion is 5 Hz, below the measured peak (§6.2, §6.5; spec amendment).

**Health check with per-trial limits, rest 2 Hz, movement limit 4 Hz** (`output/model/v6/`, folds
1–4, seed 0, inner sources 2–5): facilitation +2.81 [1.93, 3.69], +1.48 [0.80, 2.16], +1.06
[0.34, 1.78] and +2.26 [1.46, 3.06], all detected; highest pre-probe rates 4.2, 6.3, 2.2 and 5.04 Hz,
so folds 2 and 4 fail the 5 Hz criterion. Unseen sources were driven up to about 2.3 Hz above the
training limit, which leaves too little margin below the readout's peak.

**Second change.** Rest 1 Hz and movement limit 3 Hz (per trial): the working range moves down and
leaves about 2.5 Hz below the readout's peak for unseen sources; a lower rest also calibrates a larger
task probe, whose readout grows over a wider range (§6.10).

**Decision rule, written before the results of this second check.** The campaign restarts with
these settings if all four networks (folds 1–4, seed 0) detect readout facilitation on their unseen
inner source (95% interval above 0) and pass the task, rest, threshold, dose, excitability and
saturation criteria. The background criterion is then reported for every campaign run and applied
at evaluation by the readout range rule (§6.3), with the share of instances above the limit
reported per display; it is not used to change the settings again. If any of the four fails a criterion, the cause is diagnosed on training sources and
corrected before the campaign restarts, as in §6.10–6.12 (amended 25 October 2026, before the
results, at the project owner's request: a measurement or code fault is fixed, not left standing).
What is never done is to change any setting in response to a context effect, a ratio or any result on
a held-out source; none is computed before the evaluation (§6, development rule).

**Result of the second check (rest 1 Hz, movement limit 3 Hz, per trial;** `output/model/v7/`, folds
1–4, seed 0, inner sources 2–5):

| Fold (inner source) | Facilitation [95% CI] | ADM static → movement | Highest pre-probe rate | Readout peak |
| --- | --- | --- | --- | --- |
| 1 (2) | +6.57 [5.65, 7.50] | 8.16 → 8.22 | 3.3 Hz | 7.9 Hz |
| 2 (3) | +2.40 [1.46, 3.33] | 7.78 → 7.99 | 5.7 Hz | 8.0 Hz |
| 3 (4) | +3.50 [2.83, 4.17] | 7.98 → 7.82 | 1.1 Hz | 8.0 Hz |
| 4 (5) | +6.48 [5.57, 7.39] | 7.62 → 7.43 | 3.2 Hz | 8.0 Hz |

Task AUC 0.98–1.00, rest 1.0 Hz, dose-response and excitability monotone, no saturation, no silent or
fast visual neurons, in all four. With the lower rest the calibrated task probe is larger (threshold
0.022–0.023 against 0.016) and, as expected (§6.10), the readout keeps growing up to about 8 Hz
instead of 5.5 Hz. The fixed 5 Hz background criterion, set below the earlier networks' 5.5 Hz peak,
was therefore out of date: fold 2's 5.7 Hz lies inside its own network's working range. **Third
change:** the background limit is each network's measured readout peak (§6.5), which keeps the
criterion's stated purpose. Near the peak the readout grows less steeply (in fold 2's network about
0.4 spikes per Hz between 4.8 and 6.3 Hz against about 2.8 between 1 and 2.5 Hz), so an instance driven close to its peak shows a
compressed facilitation; pre-probe rates are reported per display for this reason (§6.3).

With the per-network limit all four networks pass every criterion (records rechecked with the final
code; recheck is deterministic on this GPU). By the rule above, the campaign restarts with these
settings.

### 6.13 Training many networks at once (25 October 2026)

A spiking network is simulated one millisecond after another, and each millisecond is a handful of
very small operations, so a single network keeps the GPU waiting on instruction launches rather than
computing (one network: 0.41 s per update on `jessica`, three sharing the GPU: about 0.30 s per
network-update). `model/stack.py` trains K networks of identical shape together: their parameters
are stacked along a leading network dimension and every millisecond is one set of batched operations.
Nothing is shared between the networks. Each keeps its own initial weights (built by
`network.Network` with its own seed), its own trial draws and noise (the generators of `train.train`,
seeded the same way, drawn in the same order), its own readout and its own loss; the summed loss gives
each network exactly its own gradient, and Adam acts element by element. A stacked network is
therefore the network `train.train` gives alone, up to the rounding of batched matrix products: the
largest weight difference after 20 updates was 6 × 10⁻⁸ in a trial run; the test in `tests/test_network.py`
covers 5 updates on small networks (tolerance 10⁻⁵). Over 3,000 updates the rounding differences grow, as they do in
any spiking simulation: fold 4 of seed 0, trained alone (§6.12) and in a stack, ends with different weights (largest
difference 0.067 in the input weights, whose mean size is 0.014) and the same health measures (threshold identical,
facilitation 6.48 and 6.46 spikes, readout range 7.95 and 7.96 Hz; checked 10 November 2026). A stack is the same
training procedure, not a bit-identical network.

| Networks trained together (alone on the GPU) | Seconds per update | Per network |
| --- | --- | --- |
| 1 | 0.41 | 0.41 |
| 10 | 0.56 | 0.056 |
| 20 | 0.85 | 0.042 |
| 40 | 1.87 | 0.047 |

The campaign trains the folds of one seed as one stack (`model/campaign.py --stack 20`); in the
running campaign a stack of 17 networks took 0.54 s per update (0.032 s per network, about nine times
the earlier throughput). Each trained network is written to `<run>.trained.pt`, and its health check
(`train.py --finish`, the same `prepare`/`finish` code as `train.health`) runs as a separate process
while the next stack trains. Stacks checkpoint and resume like single runs. Reports record
`trainer: stack` and the stack size. Folds 1–3 of seed 0 were trained one at a time before the switch;
fold 4 of seed 0 was also trained one at a time in the §6.12 check, so the stack's fold-4 network can be
compared with it.

### 6.14 Non-spiking twin repaired (25 October 2026, before any evaluation)

The twin's softplus output (§6.11) emitted about 90 Hz below threshold and did not learn. Its unit now
emits the **mean-field rate function of the network's own spiking neuron**: the steady firing rate of
the noisy leaky integrate-and-fire neuron (same constants, noise and reset) under a constant input that
settles its membrane at x, tabulated by simulation on a grid of x from −1 to 3 in steps of 0.01
(`network.lif_transfer`) and interpolated linearly, so it is differentiable. The twin computes the same
filtered input as the spiking neuron, with the same noise, and emits this rate instead of spikes. At
x = 0.8 the rate is 1.6 Hz, at 1.0 13 Hz, at 1.6 50 Hz; a test checks it against an independent
spiking simulation (within 10%). Unlike the spiking population (§6.10), the twin's probe response grows
monotonically with excitability, because it has no reset. Health check (25 October 2026, folds 1–4,
seed 0, one stack of four, `output/model/v8_rate/`): **all four pass every criterion**. The twin's
campaign (H2 with each encoder, 20 folds × 10 initialisations) is queued after the spiking
configurations.

### 6.15 Spinal motoneuron readout: tried, not adopted (25 October 2026)

To make the MEP analogue less abstract, a spinal stage was built (`network.SPINAL`, readout stage
`spinal`, used by no result): each muscle's cortical pool drives 64 motoneurons of the same neuron
model; motoneurons have no resting drive (silent at rest, as the paper required no background EMG); the
connection weight (0.0193) is the largest for which cortical spikes at the 3 Hz movement limit leave
them essentially silent (≤ 0.1 Hz; derived by bisection on synthetic input, re-derived by a test); the
readout counts recruited motoneurons, with its own resting threshold and 120% probe.

On the four §6.12 networks (training sources only) it detected full-body facilitation in three folds
(+16 to +43 recruited motoneurons), but recruitment was nearly all-or-none: at rest the dose-response
went from 0 to all 64 motoneurons between 0.5 and 2 × threshold, 43–63% of task trials recruited at
least 90% of the pool, and on fold 2's high-drive inner source motoneurons fired before the probe and
facilitation was negative. A spread of motoneuron thresholds (the size principle; resting levels from 0
to −0.25, −0.5 or −1) did not remove the saturation. The cause is structural: the probe makes the whole
cortical pool fire within a few milliseconds, a volley too large for the motoneurons' range, whereas a
human MEP at 120% of resting threshold is far below its maximum. A valid spinal readout would need
corticospinal volley structure (I-waves), heterogeneous connections and larger pools, each with
literature-based constants; it is left as future work, and "the readout is an analogy, not physiology"
remains a stated limitation. The stage stays in the code, switched off, with its tests.

### 6.16 Training campaign: health on training sources (25–26 October 2026)

**What ran.** 12 configurations × 20 folds × 10 initialisations = 2,400 networks: the spiking network
for H2, H0 and H1 and the non-spiking twin (§6.14) for H2, each with OpenCLIP, the DINOv2 summary
token (`dinov2_cls`) and the DINOv2 mean patch token (`dinov2_patchmean`). They ran on six CREMI GPUs
(`jessica`, `daniel`, `joe`, `vladimir`, `moneo`, `cheonech`), one configuration per machine at a time,
from 25 October 01:55 to 26 October 16:27. Every network trained and received its health report
(`output/model/campaign/<configuration>/`); none failed to run. As in every check before, health is
measured on each network's inner training source (the source after the held-out one), which the
network never trained on; no held-out source was used.

| Configuration | Healthy / 200 | Over-driven | No transfer | Facilitation only | Inner sources failing in ≥ 5 of 10 seeds (**none healthy**) |
| --- | --- | --- | --- | --- | --- |
| H2, OpenCLIP, spiking | 181 | 18 | 0 | 1 | 9, **18** |
| H2, DINOv2 summary, spiking | 143 | 41 | 11 | 5 | **3**, 9, **12**, **17**, **18**, **20** |
| H2, DINOv2 mean patch, spiking | 120 | 48 | 22 | 10 | **1**, **2**, **3**, **9**, **12**, **17**, 18, 20 |
| H0, OpenCLIP, spiking | 198 | 0 | 2 | 0 | — |
| H0, DINOv2 summary, spiking | 188 | 6 | 2 | 4 | **20** |
| H0, DINOv2 mean patch, spiking | 185 | 8 | 3 | 4 | 5 |
| H1, OpenCLIP, spiking | 190 | 10 | 0 | 0 | **18** |
| H1, DINOv2 summary, spiking | 138 | 21 | 40 | 1 | 3, **7**, **10**, 15, 17, **18**, 20 |
| H1, DINOv2 mean patch, spiking | 126 | 23 | 51 | 0 | **2**, **9**, **10**, 15, **17**, 18, **19** |
| H2, OpenCLIP, twin | 200 | 0 | 0 | 0 | — |
| H2, DINOv2 summary, twin | 171 | 21 | 8 | 0 | 3, 12, 18, 20 |
| H2, DINOv2 mean patch, twin | 176 | 18 | 6 | 0 | 9, 17 |

In total 2,016 of 2,400 networks pass every criterion (twin rows with the readout ranges measured
over the extended sweep, §6.17; 1,996 before). Only three criteria ever fail (task, facilitation,
background); threshold, dose-response, excitability, fixation, saturation, readout peak and the
visual-activity criteria pass in every network.

**Failures follow the fold, not the initialisation.** Where a fold fails, it usually fails for every
seed: 367 of the 404 failures before §6.17 (91%) lie in folds where at least 5 of 10 seeds fail. Each
source is the inner source of exactly one fold, so these data cannot tell a property of the inner
source from a property of the fold's training set (both exclude the held-out and the inner source):
on H1's sources 17 and 18, the two highest-salience sources, fold 17 trains without either. They take two
forms, which are the two sides of the same limit: the motor drive learned on the training sources does
not carry over to an unseen source at the right strength.

- **Over-driven** (background fails, nearly always with facilitation): on the inner source's movement
  frames the FDI population fires at 8–24 Hz before the probe (twin: 15–21 Hz; healthy spiking networks:
  median 1.6–3.1 Hz), past its readout peak (about 8 Hz spiking, 15.7 Hz twin), where the probe response falls
  (§6.10). The movement−static facilitation then shrinks to about zero or turns negative, so the
  facilitation failure is a consequence of the background failure. The per-trial limit of 3 Hz (§6.12)
  holds the trained sources only; nothing holds the rate on a source the network has not seen.
- **No transfer** (task fails): the population stays at rest (about 0.95 Hz) on the inner source's
  movement frames, so movement and static trials are not separated (AUC < 0.9) and nothing is
  facilitated.

**Where they come from.**

- **Encoder.** DINOv2 transfers between sources far less evenly than OpenCLIP: 3–8 failing sources
  for H2 against 2 (spiking) and 0 (twin). Input statistics explain this only in part: source 9's
  standardised DINOv2 movement vectors are about twice the typical length of the training sources'
  (2.3 × summary token, 2.0 × mean patch token), whereas most failing sources look ordinary. A modest
  shift in the feature vector, passed through a steep motor-pool input, is enough to move the rate
  from 3 Hz to either rest or past the peak.
- **H1's gate.** H1's salience gate is one value per source. On sources 17 and 18 it is 3.05 and 2.91,
  above the 99th percentile of the training movement frames in those folds (2.80 and 2.62), so it
  multiplies the movement drive beyond the trained range. This alone explains H1 with OpenCLIP (source
  18 over-driven in every seed); with DINOv2 it amplifies the encoder's uneven transfer in both
  directions (task AUC down to 0.09 on source 18, a reversed response).
- **H0** (hand-only input, no gate) is the most robust; its few failures are mostly one source per
  configuration.
- **The twin** has more headroom (readout peak about 15.7 Hz against 8 Hz, §6.17) and fails less with
  the same encoder: 176 against 120 healthy networks for H2 with the DINOv2 mean patch token, 200
  against 181 with OpenCLIP.

**Consequence for the evaluation.** If failing networks were excluded, a fold with no healthy network
would contribute no instance: 1 fold for H2 with OpenCLIP (spiking), 5–6 for H2 with DINOv2 (spiking),
up to 5 for H1 with DINOv2, none for the twin. How networks that fail health enter the evaluation was
decided on these training-source results only, after the readout ranges were re-measured (§6.17); no
training setting was changed in response to them.

### 6.17 Readout ranges re-measured, and networks that fail health (26 October 2026, before any evaluation)

**Curve extension (a measurement fault, fixed).** The excitability curve of §6.12 swept the extra FDI
current from 0 to 0.3 in 13 steps. Testing the premises of the readout range rule on all 2,400
campaign reports found that every spiking network peaks inside that sweep and falls after it, but no
twin network does: the twin's response was still rising at the last level, so its "readout range" was
the end of the test (about 14 Hz), not a peak. The sweep now runs to 0.6 in the same steps
(25 levels; `train.excitability_curve`), and a new criterion, `readout_peak_found`, requires the peak to
lie inside it (`train.diagnose`). Every campaign network's curve was recomputed on `joe`'s GPU
(`model/extend_curves.py`, rest display only); the first 13 levels reproduced the saved curves
exactly, and the extended curves were written into the health reports, with the 13-level values kept
under `*_sweep13` keys.

| | Spiking (1,800) | Twin (600) |
| --- | --- | --- |
| Peak inside the extended sweep | 1,800 | 600 |
| Readout range changed | 0 (median 8.0 Hz) | 575 (median 14.1 → 15.7 Hz; plateau, then a slow fall) |
| Background verdict changed | 0 | 20 fail → pass, 0 pass → fail |
| Excitability verdict changed | 0 | 0 |

**Premises of the rule, tested on all 2,400 networks (training sources only).**

| Premise | Result |
| --- | --- |
| Network-level criteria (visual activity, rest, threshold, dose-response, excitability, saturation, silent readout, readout peak) pass | 2,400 / 2,400 |
| The pre-probe rate rises with the injected current at every step, so a rate above the peak's means more excitation than at the peak | 2,400 / 2,400 |
| The readout peaks inside the tested range and falls beyond it | 2,400 / 2,400 |
| The peak is the readout's maximum: on inner-source movement trials, networks within their range never exceed it (13-level ranges) | 2,159 / 2,166 within range ≤ peak; largest ratio 1.005 |
| Over-driven networks read below their own peak (13-level ranges) | 216 / 234 (spiking 175 / 175; the 18 twins were those whose range was the end of the old sweep) |
| Networks that do not transfer read near rest (pre-probe < 2 Hz), a valid measurement | 145 / 145 (117 still facilitate, 19 reversed) |

**Physiology.** In humans the MEP input–output curve is sigmoid; background contraction raises its
gain 4–7× and leaves its plateau unchanged (Devanne, Lavoie & Capaday, 1997). An MEP does not fall
when the muscle is active. The model's falling readout above its peak is therefore a model property,
not physiology, and is reported as a limitation ([decision audit](decision-audit.md)).

**Rule (declared 26 October 2026, before any evaluation; spec §5.1 and §6.4 amended).**

1. A network that fails a network-level criterion is excluded (none does).
2. No network is excluded for a source-dependent health failure (task, facilitation or background on
   its inner source). Excluding is never conservative: if a failure reflects the inner source, it
   would drop an unrelated held-out source; if it reflects the fold's training set, it would drop the
   networks most likely to show null or invalid held-out effects and so favour P1 and P2. The two
   cannot be separated (§6.16). Health results are reported per network; the share of failing
   networks per configuration estimates how often its held-out readouts will be invalid.
3. Networks that do not respond to a held-out source stay in: their readouts are valid near rest.
4. A held-out display whose pre-probe FDI or ADM rate (mean over that instance's trials of the display
   and trial type) exceeds the instance's readout range is **over-driven** for that instance. Every
   criterion is computed twice: (a) with over-driven instance-displays removed (complete cases per
   contrast), as the paper removed trials with background EMG; (b) with their readouts set to the
   instance's readout maximum (the peak of its excitability curve), the least excitation consistent
   with being past the peak and the analogue of the human MEP plateau. Removing them favours "no
   detached-hand effect" when detached-hand displays are over-driven; the maximum works against it.
5. A criterion is **met** only if it is met under both (a) and (b), **not met** only if it fails under
   both, and otherwise **undetermined**, which never counts in the hypothesis's favour (also not for
   S3's requirement that a comparison model does not meet P1). These are worst-case bounds for
   outcomes that cannot be measured (Horowitz & Manski, 2000). The share of over-driven instances is
   reported per display and model.
6. The analyses restricted to healthy networks and without trimming are reported, not pass conditions.

### 6.18 Evaluation simulator (26 October 2026, before any evaluation)

`model/evaluate.py` runs one instance (trained network, hypothesis, initialisation) through the
session of §6.4 on one source and returns, per trial, the FDI and ADM probe readouts and both
populations' mean rate in the 100 ms before the probe.

- **Hypotheses as input and gate per displayed image.** H0 sees the hand-only image of the same
  family and frame, g = 1; H1 has g = 1 + s/s̄ on movement frames (1 elsewhere); the gated models (H2,
  the S3(a) visible-area model, H2-learned, H4) have g = c + (1 − c)·a on every frame of a display,
  with a from their own attachment estimate; the ungated network has g = 1. On the fixation display
  there is no visual drive and g = 1, or c for the gated models (§6.6).
- **Probe.** Resting threshold found on the fixation display with the model's fixation gate
  (`network.threshold`), task probe 1.2 × threshold on every task and fixation trial, read against the
  matched no-probe twin.
- **Two modes.** `continuous` runs the whole session at 1 ms, never reset, with the session continuing
  from the no-probe branch after each probe. `trialwise` starts each trial from rest 300 ms before its
  second frame and simulates all trials as one batch. Every model and gate value run on one session
  uses the same noise seed, so they are compared with common random numbers (a gated model with c = 1
  reproduces the ungated run exactly, tested).
- **Per instance**, as the paper per participant: task trials only; readouts beyond ± 2 SD of their
  cell mean removed (cell = display × trial type × population; untrimmed is the sensitivity
  analysis); z-normalised over both populations; averaged into cells. Pre-probe rates are kept per
  cell, untrimmed, for the readout range rule.
- **Aggregation.** The three primary displays' cells, in the human target's order, go through the
  human target's own contrast and ratio functions (`analysis/human_target.py`); intervals by the
  declared hierarchical bootstrap (source groups, then initialisations within each drawn group;
  10,000 resamples, seed 20261022); P3 from C_FDI per initialisation averaged over source groups.
- **Safeguard.** The simulator refuses a network's own held-out source unless called with
  `open_evaluation=True`, which only the frozen evaluation may do (development rule, §6).

**Equivalence of the two modes (§6.4), checked on trained networks without any context display:**
a full-body-only session on the network's inner training source (H2, OpenCLIP, fold 1, seed 0;
spiking and twin; `evaluate.py mode-check`, on `joe`).

| Check | Spiking | Twin |
| --- | --- | --- |
| Noise off: trials identical between modes | 100 / 100 (largest difference 0) | 100 / 100 within 9 × 10⁻⁵ (float32 rounding) |
| Noise on: continuous run vs 20 trialwise runs, Welch t per cell (3 trial types × 4 measures), Holm | No cell differs (smallest adjusted p 0.53) | No cell differs (smallest adjusted p 0.14) |

The feedforward networks are therefore simulated trialwise; the recurrent variant will be simulated
continuously (superseded on 9 November 2026: its mode check passed, so it is also simulated trialwise, §6.20). Tests: `tests/test_evaluate.py` (models and gates, reproducibility, common random
numbers, mode equivalence without noise, probe twin, held-out refusal, trimming and normalisation,
contrasts through the human code, the two-level bootstrap).

### 6.19 Criteria, fit of c and Gate 2 checks (declared 26 October 2026, before any of them is run)

Everything below was written, implemented and tested on synthetic data before any fit, prediction or
sweep was run on a trained network.

**Batched simulation.** `evaluate.simulate_grid` runs several models or probe strengths on one
session in one batch, every copy sharing every noise draw. For one model it is bit-identical to the
§6.18 trialwise simulation (checked against the committed code), so §6.18's validation carries over.

**ADM readout range.** The over-driven rule applies to each population with its own range. The ADM
population's excitability curve is measured as the FDI one (extra current into the ADM bias, its rate
and response; `extend_curves.py --population adm`); its peak response is the ADM readout maximum. The
FDI peak response is the FDI readout maximum. Health criteria still use the FDI curve.

**Learned pathways on training sources (a fault, fixed).** H2-learned's and H4's tables scored every
training source with the pathway fitted on it. On held-out sources (the evaluation) each source is
scored by a pathway that never saw it. In-sample values are not comparable: H4's whitened
principal-component distance of in-sample full-body images (median 4.06, fold 1, OpenCLIP) exceeds
that of a left-out source (2.40), because a new source differs mostly in the discarded dimensions, so
in-sample m was near 0 (full body 0.06–0.24) against ≈ 0.7 out of sample; H2-learned's was inflated
(0.98 against 0.69). For the fit of c, every training source s of fold f is now scored by the pathway
fitted without both f and s, with its own calibration (`learned_context.py crossfit`,
`gates_crossfit.csv`). Cross-fitted means match the held-out ones (full body 0.67–0.72; upper limb
0.715 H2-learned, 0.04–0.41 H4). The declared definitions of both pathways are unchanged. Reported as
found: H2-learned's full-body m is bimodal across sources (held out: 0 for sources 2, 3 and 11, 1 for
most others), so its gate closes the full body of some sources; and H4's distance ignores novelty
outside its retained components (a limitation of the declared measure).

**Criteria (`model/criteria.py`).** Per instance and treatment (§6.17): a cell (display × trial type
× population) is over-driven when that population's mean pre-probe rate exceeds its readout range;
'remove' drops its readouts before trimming and normalisation, 'maximum' sets them to the
population's readout maximum. Contrasts are computed per instance and averaged over the instances
that have them; a ratio uses the instances complete for all its terms. One set of hierarchical-
bootstrap draws (10,000, seed 20261022) serves all quantities of an analysis; paired comparisons are
differenced per matched instance (same source and initialisation) before resampling.

| Criterion | Computation |
| --- | --- |
| P1 | Mean C_FDI > 0 and its 95% interval above 0 |
| P2 | 95% intervals of Δ(FB, FDI) and Δ(UL, FDI) above 0 |
| P3 | C_FDI averaged over source groups, per initialisation: positive in ≥ 80% of initialisations |
| S1, S2 | Ratio of instance means inside the human 95% interval (participant_z: S1 [−0.667, 0.379], S2 [0.342, 1.781], read from `output/human_target/ratios.csv`); not met if the denominator is ≤ 0, where the ratio has no meaning |
| S3(b) | H0 does not meet P1, and the paired difference C_FDI(primary) − C_FDI(H0) has its interval above 0 |
| S3(a) | For both matched control pairs, the paired difference of [Δ(x) − Δ(y)] between the primary model and the visible-area model has its interval above 0 |
| Verdict | Met under both treatments: met; under neither: not met; otherwise undetermined |
| Decision rule | Met if P1, P2, P3, S1, S2, S3 (primary encoder) and P1 (both robustness encoders) are all met; not met if any is not met; otherwise undetermined |

**Fit of c (`model/fit_gate.py`; §6.6 as declared, with three additions).** (1) All 21 grid values
and the four gated models (H2, S3(a) visible area, H2-learned, H4) of one network run in one batch with
common random numbers. (2) The fit is made as declared (raw readouts) and under each treatment, and
the evaluation uses c from the fit under the same treatment, so each treatment is applied throughout.
The raw fit is reported. (3) Values of c whose source-mean Δ(FB, FDI) ≤ 0 are not candidates; if none
remains the fit is undefined and the network has no instance for that model and treatment. The resting
threshold is asserted to be identical for c = 0 and 1 (the gate only scales visual input, which is
silent at rest). Within a source, readouts of both displays are trimmed and z-normalised together, as
declared; the ratio within a source does not depend on that scaling, only the weights of sources in
the source means do. H2-learned and H4 use the cross-fitted tables above.

**Gate 2 checks (`model/gate2.py`), on each network's inner training source only.**

- *Distinct control predictions.* Every H0, H1 and H2 spiking network (three encoders) runs the six
  control displays; H2 with its fitted c per treatment. Prediction per network: each control's
  Δ(FDI) and the two matched-pair differences (8 numbers). Two hypotheses make different predictions
  if at least one of the 8 paired differences between their networks of the same fold and
  initialisation has a two-sided hierarchical-bootstrap p < .05 after Holm correction over the 8,
  under both treatments. Gate 2's condition is met if H0–H1, H0–H2 and H1–H2 are all distinct with the
  primary encoder; the robustness encoders are reported. The S3(a) visible-area model is not run on the
  controls before the evaluation, and no paper display other than the full body is simulated, so no
  criterion is previewed. (Superseded 11 November 2026: the rehearsal of §6.25 ran the visible-area model on
  the inner-source controls.)
- *Probe-strength sweep.* Every network, full-body trials of its inner source, probe at 1.0, 1.1, …,
  1.5 × its resting threshold in one batch with common random numbers. A network varies smoothly with
  strength if the mean FDI readout on static and on movement trials both rise with strength (Spearman ≥
  0.9, the dose-response threshold of §6.5). The condition is met for a configuration if every network
  meets it; failures are listed. Full-body facilitation at each strength is reported, to show whether
  the 120% probe sits on a knife edge.

No model setting is changed in response to any of these results; a fault in code or measurement is
fixed and reported, as in §6.10–6.17.

**Results (8–9 November 2026; training sources only; `output/model/gate_fit`, `output/model/gate2`).**
All 2,400 ADM excitability curves peaked inside the sweep (median ADM readout range 4.8 Hz spiking,
14.1 Hz twin; FDI 7.95 and 15.7 Hz). c was fitted for all 1,200 H2 networks, the sweep ran on all 2,400
networks and the predictions on all 1,800 H0/H1/H2 spiking networks. Fourteen fits that ran out of GPU
memory were rerun; no result is missing.

- *Fit of c: the target is outside the reachable range.* With the gate fully closed (c = 0) the source-mean
  ratio Δ(DH)/Δ(FB) is ≈ 0 (median −0.00 to 0.02 across configurations and gates), never near −0.10: a
  gate only scales the visual drive, so a closed gate removes the detached hand's facilitation but cannot
  push it below the static baseline. The target −0.10 lies inside a network's ratio range in at most 2 of
  200 networks per configuration and gate. The declared rule (closest ratio) therefore gives c = 0 in
  almost every OpenCLIP and twin network (spiking OpenCLIP: median 0.00, range 0–0.05, all four gates;
  every twin configuration: median 0.00). Where the curve is flat the choice carries no information:
  in H2 DINOv2 patch-mean (spiking) the ratio is ≈ 0 at both ends (c = 1: 0.00), and c spreads over 0–1
  (median 0.95 area, 0.72–0.80 forearm and familiarity, 0.00 continuity). The treatments agree (remove =
  maximum in 200/200 OpenCLIP networks; 146–200 elsewhere), and no fit is undefined. This is reported
  as found: the declared target and the declared gate are kept, and the evaluation uses these c.
- *The ungated network already separates the displays (recorded 10 November 2026 from the saved fit curves,
  after the [independent review](independent-review.md), finding F2; nothing new was simulated).* The grid's
  last value, c = 1, is the ungated network (g = 1 on every display). Its source-mean ratio Δ(DH)/Δ(FB) on the
  19 training sources, as median [5%, 95%] over networks (`fit_gate.py --summary`):

  | Configuration | Ungated ratio | Δ(FB), Δ(DH) (instance SDs) | Ungated ratio inside the human interval [−0.67, 0.35] |
  | --- | --- | --- | --- |
  | OpenCLIP, spiking | 0.49 [0.35, 0.71] | 1.80, 0.91 | 6% of networks |
  | OpenCLIP, twin | 0.37 [0.17, 0.59] | 2.31, 0.85 | 43% |
  | DINOv2 summary, spiking | 0.04 [0.01, 0.14] | 1.52, 0.07 | 100% |
  | DINOv2 summary, twin | 0.08 [0.02, 0.21] | 1.86, 0.14 | 100% |
  | DINOv2 mean patch, spiking | 0.00 [−0.00, 0.02] | 1.48, 0.00 | 100% |
  | DINOv2 mean patch, twin | 0.03 [0.01, 0.08] | 1.89, 0.06 | 100% |
  | OpenCLIP recurrent | 0.53 [0.35, 0.72] | 1.81, 0.95 | 4% |
  | OpenCLIP robustness variations | medians 0.28 (`lr3e-4`) to 0.64 (`lr3e-3`) | — | 0–62% |

  No detached-hand cell is over-driven in the ungated run (share 0.000 in every configuration), so these are
  valid readouts of a weak response, not the falling readout of §6.10. Three consequences, stated before the
  evaluation and without changing any setting:
  1. **§7's expectation was wrong.** It expected the ungated detached-hand effect to be at least as large as
     the full-body one (from the Gate 1 transfer gains of 1.24–1.75). The trained network responds to the
     silhouette half as much as to the full body with OpenCLIP and hardly at all with DINOv2. The network is
     trained and standardised on full-body images only, so the silhouette lies outside its training
     distribution and the learned mapping transfers weakly. Gate 1's reversal concerned the size of the feature
     change, not a trained, direction-specific readout.
  2. **The gate is probably not necessary for P1.** With Δ(FB) = 1.80 and Δ(DH) = 0.91, the ungated C_FDI is
     positive unless the upper-limb effect is near zero or negative (the upper limb has not been simulated).
     With OpenCLIP the gate matters for S1 (the ungated ratio is outside the human interval in 94% of networks);
     with DINOv2 the gate does nothing, so P1 with the robustness encoders does not test it.
  3. **The fit of c is not identified.** With OpenCLIP every c from 0 to a median of 0.45 keeps the training-source
     ratio inside the human interval; with DINOv2 the ratio is not monotone in c (it peaks near 0.15 around
     c = 0.3–0.4 and is about 0 at both ends), so c is arbitrary there.
  The comparison of H2 with the ungated network is therefore the test of necessity and is reported beside every
  H2 result (spec amendment of 10 November 2026).
- *Distinct control predictions: met.* With the primary encoder (OpenCLIP) H0–H1, H0–H2 and H1–H2 are all
  distinct under both treatments (200 matched instances each; Holm-corrected p < .05 for 7, 8 and 5 of the
  8 quantities). The robustness encoders are distinct for all three pairs as well (DINOv2 summary: 6, 7, 5
  quantities; mean patch token: 6, 6, 3).
- *Probe-strength sweep.* Every network of ten of the 12 configurations rises smoothly with strength,
  including the four with the primary encoder (H0, H1, H2 spiking and the H2 twin, 800 networks) and all
  six H2 configurations. Over all 12 configurations 2,397 of 2,400 networks do; the three that do not
  are H1 with a DINOv2 encoder (`health_h1_dinov2_cls_snn_fold17_seed3`, `…_fold17_seed8`,
  `health_h1_dinov2_patchmean_snn_fold9_seed0`), whose movement-trial (or static) FDI readout stays at
  ≈ 0–0.3 spikes across strengths, so ties put Spearman at 0.83–0.85: a silent readout, not a reversal.
  Median full-body facilitation rises steadily from 1.0 to 1.5 × threshold in every configuration
  (H2 OpenCLIP spiking 4.1 → 6.4; positive in 93–96% of its networks at every strength), so the 120%
  probe is not on a knife edge.
- **Gate 2: met.** Its conditions (§6.20) are met by the feedforward network with the primary encoder:
  distinct H0, H1 and H2 control predictions, and every network's probe response smooth in strength. The
  three non-smooth networks belong to robustness-encoder configurations of H1, which are reported, as
  the robustness encoders' predictions are. Activity was stable and not saturated on training sources
  (§6.16–6.17). The feedforward spiking network therefore stays the primary variant (§6.20); the
  recurrent network is scored as the ablation.

### 6.19a Additions after the independent review (declared 10 November 2026, before any evaluation)

Spec amendment of 10 November 2026; [independent review](independent-review.md). No setting, target, criterion
or decision rule changes. Written, implemented and tested on synthetic data before use.

- **Necessity of the gate** (`criteria.necessity`). The ungated network is scored with every criterion; the
  paired difference C_FDI(H2) − C_FDI(ungated) over matched instances is reported with its interval under each
  treatment and on the readouts as simulated. The gate is called necessary for a criterion only if the
  ungated network does not meet it while H2 does. Given the ungated ratios above, the expected outcome is:
  not necessary for P1; necessary for S1 with OpenCLIP only; inert with DINOv2.
- **Readouts as simulated.** Every criterion is also computed with no treatment of over-driven cells
  (`criteria.treated_cells(..., treatment=None)`). The remove and maximum treatments of §6.17 are a
  sensitivity analysis, not worst-case bounds in the sense of Horowitz & Manski (2000): "remove" is a
  complete-case analysis and "maximum" imputes one high value, so the lower extreme is never imputed, and for
  an over-driven full-body movement cell both are neutral or favourable to P2 relative to the measured value.
- **Sensitivity to c** (`fit_gate.sensitivity_c`). c⁺ is the largest grid value such that the training-source
  ratio stays inside the human 95% interval of Δ(DH)/Δ(FB), [−0.67, 0.35], for every grid value from 0 to c⁺,
  per network and treatment, from the saved curves. H2 is also evaluated at c⁺, outside the decision rule.
  `fit_gate.py --summary` prints its distribution. *Values (10 November 2026, saved curves, both
  treatments):* OpenCLIP spiking median 0.45 (range 0.30–1.00), OpenCLIP twin 0.78 (0.35–1.00), every DINOv2
  configuration 1.00 in every network (the ungated network is already inside the interval), for the continuity
  and the visible-area gate alike; never undefined.
- **What is informative for H2.** P1, P3, S1 and S3(b) are built in (a is exactly 1, 1 and 0 for the three paper
  displays in every source, and c = 0); the full-body half of P2 was calibrated in §6.10–6.12 against
  facilitation on unseen inner sources; S3(a)'s H2 side is known from the Gate 2 predictions (stub − gap stub
  and arm − hand window positive in 20 of 20 inner sources with OpenCLIP). The upper-limb half of P2 and S2
  are the tests that remain open. §7's table is to be read with this.
- **Gate 2's "distinct predictions"** holds largely by construction (H0 sees the same hand-only image in every
  display; H2 closes the gap stub and the hand window). It confirms that the three code paths differ, not that
  the hypotheses are separable on data.

### 6.20 Recurrent variant (declared 8 November 2026, before any recurrent network is trained)

Spec §6.3 plans a recurrent variant of the network, and Gate 2 selects the primary variant (spec §5.2,
§8). Everything below was written, implemented and tested before any recurrent network was trained, and
before any result of the fit of c or of the Gate 2 checks existed.

- **Architecture.** As §6.1, plus trainable weights W_rec (256 × 256) between the visual neurons: the
  visual input becomes s(W_in x + b_V + W_rec S_V(t − 1) + σξ), with S_V(t − 1) the visual output of the
  previous millisecond (spikes; rates in a twin). No self-connections (diagonal fixed at 0). Nothing else
  changes (`network.py`, `recurrent=True` in the configuration).
- **Initialisation: W_rec = 0.** It is created after the other weights without a random draw, so each
  recurrent network starts as the feedforward network of the same seed, with the same initial weights,
  trial draws and noise (tested: identical outputs until W_rec changes). The two variants then differ only
  by what training puts into W_rec, matched per fold and seed. A random initial W_rec would need a scale
  that no source fixes and would change the starting network as well as the architecture. The gradient
  reaches W_rec from the first update (tested).
- **Training.** Identical to §6.2 (objective, regularisers, 3,000 updates, learning rate, data, 650-ms
  trial windows from rest), stacked as in §6.13 (extended; tested equal to one-at-a-time training).
  Recurrence is therefore trained on 650-ms windows only; longer memory is not trained for, and the
  continuous session shows whatever the trained W_rec carries across trials. One update costs about 9%
  more than the feedforward network's.
- **Scope.** H2 spiking, OpenCLIP, 20 folds × 10 initialisations (200 networks, `h2_openclip_snn_rec`),
  with the health check of §6.5 and the FDI and ADM readout ranges of §6.17 and §6.19. This is the
  "recurrent vs feedforward" ablation of the next-phase plan (W7) on the primary configuration.
- **Simulation mode.** §6.18's mode check is run on recurrent networks (inner training source, full body
  only). The trialwise mode is used for them only if it passes as the feedforward network did (noise off:
  trials identical up to float rounding; noise on: no cell differs after Holm). Otherwise every
  simulation of a recurrent network (fit of c, Gate 2 checks, evaluation) runs the continuous session.
  *Result (9 November 2026; H2 OpenCLIP recurrent, fold 1, seed 0, `evaluate.py mode-check`):* noise off,
  100/100 trials identical (largest difference 0); noise on, no cell differs (smallest adjusted p 0.67).
  The trialwise mode is therefore used for the recurrent networks too (this replaces the expectation in
  §6.18 that they would be simulated continuously).
- **Results (9 November 2026; training sources only).** All 200 recurrent networks trained; 180 healthy on
  their inner source (feedforward: 181), failing on the same criteria (facilitation, background). The
  recurrent weights are used: the mean absolute recurrent input of the visual layer is a median 29% of the
  feedforward input (range 19–50%), and the norm of W_rec (median 21.9) is twice that of W_in (10.9), so no
  network is effectively feedforward (`model/recurrence.py`, `output/model/recurrence`). The fit of c gives
  c = 0 for every recurrent network and gate, under every treatment; the −0.10 target lies inside no
  network's ratio range (as in the feedforward network, §6.19).
- **Selection at Gate 2 (rule fixed now).** The feedforward spiking network stays the primary variant if
  its configurations meet Gate 2's conditions (§6.19: distinct H0, H1 and H2 control predictions with the
  primary encoder; every network's probe response smooth in strength). The recurrent variant becomes
  primary only if the feedforward network fails them; H0 and H1 recurrent networks are then trained, and
  the recurrent configuration must meet the same conditions. The simpler network is preferred when both
  are usable (spec §8's fallback simplifies, never adds detail), and the rule uses only Gate 2's
  conditions, which preview no criterion. Either way the other variant is scored with every criterion and
  reported as the ablation; neither replaces the primary after results are seen.
- **Reported per network:** the norm of the trained W_rec and the mean absolute recurrent input relative
  to the mean absolute feedforward input of the visual layer on full-body trials of the inner training
  source, so that a network whose training left W_rec near zero is recognisable as effectively
  feedforward.

### 6.21 Robustness variations (declared 8 November 2026, before any of them is trained)

The settings of §6.1–6.2 that no literature value fixes are varied one at a time from the primary
configuration (H2, spiking, feedforward, OpenCLIP), as decided on 25 October 2026 (§8) and listed in spec
§6.3 for the time constants and the time step:

| Name | Change (primary value) |
| --- | --- |
| `nv128`, `nv512` | Visual layer of 128 or 512 neurons (256) |
| `lr3e-4`, `lr3e-3` | Learning rate 3 × 10⁻⁴ or 3 × 10⁻³ (10⁻³) |
| `u6000` | 6,000 updates (3,000) |
| `tm10`, `tm40` | Membrane time constant 10 or 40 ms (20) |
| `ts2`, `ts10` | Synaptic time constant 2 or 10 ms (5) |
| `dt0.5` | Time step 0.5 ms (1 ms), on a subset |

- **Each variation:** 20 folds × initialisations 0–2 (the primary's seeds, so every network has a matched
  primary network), trained, health-checked and given FDI and ADM readout ranges exactly as the primary;
  c fitted per network as in §6.19; evaluated once, in the frozen evaluation, with the primary model H2
  under both treatments and scored with every criterion of spec §5.2. Nothing else changes: the input
  noise is re-derived from the time constants so that the resting membrane SD stays 0.1 θ, and the motor
  limits stay in Hz (`train.VARIATIONS`, `campaign.py --variation`; tested: each variation changes one
  declared setting, and stacks follow it).
- **P3 with three initialisations** requires C_FDI positive in all three (at least 80%).
- **Role.** Reported beside the robustness encoders as robustness of the primary result; not part of the
  decision rule of spec §5.2, and never a replacement for the primary configuration. A variation whose
  networks fail health is treated by the rule of §6.17 (no exclusion).
- **Time step 0.5 ms**, on a subset (H2, OpenCLIP, 20 folds × initialisation 0): the trial simulator,
  trainer, probe and readout count in 1-ms steps in about 60 places, so this variation needs every one of
  them expressed in time. Its implementation and tests will be committed before it is run, and before the
  evaluation is opened.
  *Implemented 10 November 2026, before any 0.5-ms network was trained* (`train.VARIATIONS['dt0.5']`, one
  changed setting, `dt`). Every duration (settling, second frame, task window, probe delay, 100-ms background
  window, 55-ms readout, the sweeps of the health check) is converted by `Network.steps(ms)`, every rate by
  `Network.hz`, and the probe lasts 1 ms (two steps); the decay constants and the input noise already followed
  the step (resting membrane SD 0.1 θ, tested at 0.5 ms). The continuous session is not written for it and
  refuses it; the feedforward network is simulated trialwise (§6.18). Checks: the 169 earlier tests pass
  unchanged; with the refactored code four stored campaign networks (H2 spiking, H2 twin, H1 DINOv2, H0) give
  **exactly** their stored health values at 1 ms (threshold, dose-response, facilitation, background rate,
  excitability curve, fixation rates; `jessica`, 10 November); six new tests cover the grid, units and noise,
  equal rates in Hz at both steps (within 15%), the probe and readout, training and stacked training, and an
  evaluation session at 0.5 ms. A stack of 20 needs about twice the memory and time of a 1-ms stack.
  *Results (10 November 2026, `jessica`, 21:52–23:18; training sources only).* All 20 networks trained in one
  stack; 18 are healthy on their inner source (matched primary networks of seed 0: 19), failing on
  facilitation and background in folds 8 and 17 (the primary fails fold 17). Compared with the matched primary
  networks, median over networks: full-body facilitation 5.8 against 5.0 spikes, highest pre-probe rate 3.0
  against 3.1 Hz, rest 0.95 against 0.98 Hz, task AUC 1.00 in both. Three quantities move with the step: the
  resting threshold halves (0.011 against 0.021, the 1-ms probe being two steps of the same current), the FDI
  readout range falls from 7.95 to 6.37 Hz and the ADM range rises from 4.79 to 6.47 Hz (every curve peaks
  inside the sweep), so the position of the readout peak depends on the time step and is not a constant of
  the model. Fit of c: c = 0 in every network, gate and treatment; ungated ratio 0.51 [0.42, 0.64] against
  0.60 [0.43, 0.78]; c⁺ 0.50 against 0.45 for the 200 primary networks. The closed-gate ratio is 0.05
  [0.03, 0.05] instead of 0.00: with one initialisation every network meets the same noise draws on a source,
  so a noise-level detached-hand difference repeats across networks; it is far inside the human interval. The
  closed-gate boundary of §6.19 therefore holds at 0.5 ms.

**Results (9 November 2026; training sources only).** All 540 networks trained (60 per variation).
Healthy on their inner source: `nv128` 55, `nv512` 54, `lr3e-4` 54, `lr3e-3` 55, `u6000` 57, `tm10` 60,
`tm40` 52, `ts2` 54, `ts10` 55 of 60 (primary 181 of 200), failing on facilitation and background as the
primary does. ADM curves measured and applied for all of them. The fit of c gives c = 0 for every
network, gate and treatment in every variation; the −0.10 target lies inside a network's ratio range in 9
of 2,160 network–gate pairs (`u6000` 7, `lr3e-3` 2). The closed-gate boundary of §6.19 therefore holds
across every varied setting. The 0.5-ms time step was implemented and run on 10 November 2026 (above).

### 6.22 Evaluation driver and its lock (10 November 2026, before any evaluation)

`model/run_evaluation.py` is the one program that runs the held-out evaluation (review finding F10: until
now the criteria existed as functions with nothing that assembled them, and the held-out guard was an
argument).

- **`simulate`.** Each campaign network runs on its held-out source: the primary session (full body, upper
  limb, silhouette), the paired rectangle session and the control session (§2), every model of the network in
  one batch with common random numbers. For an H2 network these are H2, the visible-area model, H2-learned
  and H4 at the c fitted under each analysis (§6.19), H2 at c⁺ (§6.19a) and the ungated network, each distinct
  gate and c simulated once; an H0 or H1 network runs its own model. One record per network holds every
  trial, the readout ranges and the health verdict.
- **`score`.** Per encoder and analysis (readouts as simulated, remove, maximum): P1–S2 for every model
  (`criteria.score`), S3(b) against the matched H0 network, S3(a) against the visible-area model on both
  control pairs, the necessity of the gate (H2 − ungated, and c⁺ − ungated), over-driven shares per display,
  then the combined verdicts, whether the gate is necessary for each criterion, and the decision rule. The
  declared repetitions follow: without reference 17, healthy networks only, untrimmed, rectangle detached hand.
  The comparison configurations of the primary encoder (twin, recurrent variant, robustness variations,
  all-context ablation) are scored the same way, as H2 and as the ungated network, without S3.
- **Lock.** `simulate` refuses to show a network its held-out source unless `config/freeze.json` exists and
  every file it lists (the model code, the human-target code, the spec and its configuration, the continuity
  table, the human ratios, the feature manifest, the learned gate tables) still has its recorded hash. The
  `freeze` step writes that record once, at the freeze (11 November 2026, spec §8), and it is then committed and pushed. The
  check sits inside `simulate_network`, so no other caller can bypass it; a rehearsal may name another source
  but never the held-out one and never the upper limb.
- **Tests** (`tests/test_run_evaluation.py`, synthetic features, small networks): the lock opens only with an
  unchanged record; runs and labels follow the fit; an open gate equals the ungated network exactly, so its
  necessity difference is 0; verdicts, S3, repetitions and reproducibility.
- **Rehearsal on real networks** (10 November 2026, `jessica`; inner source, full body, silhouette and
  controls only, displays already simulated there; nothing saved): one network each of H2 OpenCLIP, H1
  OpenCLIP, H0 DINOv2 summary and the H2 DINOv2 summary twin ran through `simulate_network` in 2–9 s, and the
  control movement effects of the three spiking networks equal the stored Gate 2 predictions of §6.19 to the
  printed precision. The real-data path is therefore the one that produced the Gate 2 checks.

### 6.23 All-context training ablation (declared 10 November 2026, before any such network is trained)

Spec §5.2 and §6.3 list training on all contexts as an exploratory ablation without a procedure. The
ungated results of §6.19 make it the most informative analysis still missing: the full-body-trained network
responds weakly to the silhouette without any gate, and the obvious explanation is that it has never seen
one. This ablation tests that explanation. Everything below is written, implemented and tested before any
all-context network is trained.

- **What changes.** Training trials come from the three paper displays (full body, upper limb, silhouette
  detached hand) of the same 18 training sources: every training family in every display, drawn with equal
  probability, and the input standardisation is fitted on exactly those images (`train.VARIATIONS['allctx']`,
  one changed setting, `displays`). The gate is 1 on every training trial, so this is the display network
  with experience of all displays. Nothing else changes: objective, regularisers (each motor population near
  rest and below 3 Hz on movement frames, on every display), 3,000 updates, learning rate, seeds.
- **Scope.** OpenCLIP, spiking, feedforward, 20 folds × initialisations 0–2 (60 networks,
  `h2_openclip_snn_allctx`), matched by fold and seed to primary networks, as the robustness variations.
  Health check as the primary (full-body trials of the inner source), FDI and ADM readout ranges, fit of c by
  the declared procedure.
- **Use.** In the frozen evaluation it is scored once, as the ungated network and as H2 with its fitted c,
  with every criterion, and reported as the ablation. It is not part of the decision rule and never replaces
  the primary configuration. No setting of any other configuration changes in response to it.
- **What is read before the evaluation.** The fit's grid value c = 1 gives the ungated ratio Δ(DH)/Δ(FB) on
  the 19 non-held-out sources, as §6.19 gives it for the primary (0.49). Here 18 of those sources were trained
  on in the silhouette display, so the ratio is largely in-sample; the inner source's is out of sample.
- **Reading, declared now.** If the ungated ratio rises towards 1, the weak detached-hand response of the
  primary network is a training-distribution effect: a network with experience of detached hands
  facilitates for them, and only then does a gate have work to do in producing the human pattern. If the
  ratio stays near the primary's, the weak response is not explained by unfamiliarity with the display.
  Either outcome is reported; neither changes the primary analysis.

**Results (10 November 2026, `jessica`; training sources only; no upper-limb readout and no held-out source).**
All 60 networks trained in three stacks (19:32–21:10); 57 are healthy on their inner source (the matched 60
primary networks: 55), the three failures being fold 8 (inner source 9) in every seed, on facilitation and
background as in the primary. Thresholds, rest rates and readout ranges equal the primary's (FDI 7.95 Hz, ADM
4.77 Hz; every ADM curve peaks inside the sweep). Fit of c from the saved curves (`fit_gate.py --summary`):

| | Primary, same folds and seeds (60) | All-context (60) |
| --- | --- | --- |
| Ungated ratio Δ(DH)/Δ(FB), median [5%, 95%] of networks | 0.53 [0.35, 0.72] | **1.14 [1.03, 1.25]** |
| Δ(FB), Δ(DH), ungated (instance SDs) | 1.77, 0.94 | 1.80, 2.05 |
| Ungated ratio inside the human interval [−0.67, 0.35] | 5% of networks | 0% |
| Over-driven detached-hand share, ungated | 0.000 | 0.003 |
| Closed-gate ratio (c = 0) | 0.00 [−0.05, 0.02] | 0.00 [−0.05, 0.02] |
| Fitted c, every gate and treatment | 0 | 0 |
| c⁺ (continuity gate), median [range] | 0.45 [0.30, 1.00] | 0.25 [0.20, 0.30] |

By the reading declared above, **the primary network's weak detached-hand response is a training-distribution
effect.** A network that has seen detached hands facilitates for them slightly more than for the full body
(the ratio rises almost linearly with c, from 0 to 1.14), as Gate 1's larger detached-hand signal suggested.
Full-body facilitation is unchanged (1.80 against 1.77), so the difference lies in the detached hand alone.
Two things follow, both stated before the evaluation:

1. The human-like ordering of the primary *ungated* network (§6.19) reflects what it was trained on, not a
   property of the displays or of attachment. It must not be offered as evidence for the hypothesis.
2. With experience of every display, the ungated network does not give the human pattern (ratio above 1,
   outside the human interval in every network), and a gate is then needed to obtain it: there the gate has
   work to do, and c is better constrained (c⁺ 0.25 against 0.45). Whether the gate is necessary therefore
   depends on the training diet, and the report must give both diets side by side.

The ratio is largely in-sample for the silhouette (18 of 19 fit sources were trained on in that display); the
evaluation scores this configuration on held-out sources, as the ungated network and as H2.

### 6.24 Ablation table (declared 11 November 2026, before any evaluation)

Final-phase plan B1 (the plan's W7). Each row names the two things compared and the fields of
`output/model/evaluation/result.json` that the reports set side by side. **No new training, statistic or
criterion is introduced:** every field below is already computed by `run_evaluation.report` (§6.22). A
comparison between configurations is read from their separate scores; it is not a paired test. The twin and
the recurrent networks share the primary's folds and seeds (0–9) but are different trained networks; the
all-context and robustness networks use seeds 0–2 and the 0.5-ms networks seed 0, so the primary's 200
instances are not matched to them. A matched-subset comparison (same folds and seeds) is not declared and,
if made, is labelled exploratory. `A` stands for each analysis (`raw`, `remove`, `maximum`); `c` for a comparison configuration.

| Ablation | Compared | Fields (`result.json`) | Reading |
| --- | --- | --- | --- |
| Gate on vs off | H2 vs the ungated network, same networks, sessions and noise | `main.openclip.analyses.A.necessity`; `main.openclip.gate_necessary`; `main.openclip.verdicts.{h2,ungated}` | The declared test of necessity (spec §5.2, 10 November 2026); also per robustness encoder |
| Full-body vs all-context training | `main.openclip` vs `configurations.snn_allctx` | `….analyses.A.models.{h2,ungated}.{C_FDI,delta_FB,delta_UL,S1_ratio,S2_ratio}`; `….gate_necessary`; `….analyses.A.necessity` | Whether the gate's necessity depends on the training diet (§6.23) |
| Spiking vs non-spiking twin | `main.openclip` vs `configurations.rate` | `….verdicts.h2`, `….verdicts.ungated`, `….analyses.A.models.h2.{C_FDI,delta_UL,S2_ratio}`, `….gate_necessary` | Whether spiking dynamics matter for the verdicts (§6.14) |
| Feedforward vs recurrent | `main.openclip` vs `configurations.snn_rec` | as above | Whether recurrence within the visual layer matters (§6.20) |
| With vs without reference 17 | `main.openclip` vs `without_reference_17.openclip` | `….verdicts`, `….gate_necessary`, `….analyses.A.models.h2.C_FDI` | Whether the source with the clothing issue carries the result (spec §7.1) |
| Silhouette vs rectangle detached hand | `main.openclip` vs `rectangle.openclip` | `….verdicts`, `….analyses.A.models.h2.{C_FDI,S1_ratio}` | Effect of a visible surface; H2 predicts little of the contrast with the rectangle (a = 0.80; §7) |
| Robustness settings | `main.openclip` vs `configurations.{snn_tm10, snn_tm40, snn_ts2, snn_ts10, snn_lr3e-4, snn_lr3e-3, snn_nv128, snn_nv512, snn_u6000, snn_dt0.5}` | `….verdicts.h2`, `….gate_necessary`, `….analyses.A.models.h2.{C_FDI,delta_UL,S2_ratio}` | Whether settings without a literature value carry the result (§6.21) |
| Final frame vs sequence | — | — | **Null by construction** for the feedforward network: its state at the probe depends on the second frame alone (residual < e⁻¹², §6.4), and the evaluation simulates each trial from rest 300 ms before its second frame (§6.18). Not run |

The tables of the reports are produced by `analysis/report_figures.robustness_table` (verdicts, gate
necessity and C_FDI per scored set) and `effects_table` (contrasts and ratios per model and analysis).

### 6.25 Rehearsal of the evaluation on training sources (11 November 2026)

Final-phase plan A3; `scripts/rehearse.py`, run on `joe` (three workers, one RTX 4000 Ada). Every one of the
3,220 networks ran through the evaluation's own code (`run_evaluation.simulate_network`) on its inner source,
with the full body and the silhouette (primary session) and the six controls; no upper limb, no rectangle and
no held-out source, which the code refuses. Sessions here have two displays instead of three, so block orders
and z-scoring differ from the evaluation's: the values preview the pipeline, not the evaluation.

**Cost.** First pass: 2,809 networks ran and 411 ran out of GPU memory, all late in the run. Each process's
memory grew by about 10 MB per network because snnTorch's neuron registry kept every network alive; fixed
(`network.unregister`, change log), the 411 were rerun with none failing, and memory stayed flat (1.4–2.6 GB
per process). Three networks re-simulated with the fixed code gave records identical to the stored ones.
In all: 3,220 records, 0 failures; 3.1 GPU-process hours (median 4.0 s per network with three processes
sharing the GPU, 95th percentile 4.5 s, longest 12.8 s for the 0.5-ms networks); 0.27 MB per record, 690 MB
in all. The evaluation adds the upper limb to the primary session and a rectangle session, so it is expected
to take about twice as long: roughly 6 GPU-process hours, one afternoon on one lab PC or less on two.

**What it shows (OpenCLIP spiking unless stated; over-driven removed).**
- *Gate on the detached hand.* The paired difference of (Δ(FB) − Δ(DH)) between H2 and the ungated network is
  +1.31 [1.16, 1.48]; Δ(DH) is −0.01 for H2 and 0.93 for the ungated network (Δ(FB) 1.81), as in the fit of c
  (§6.19). Positive in every H2 configuration: all-context +2.17, twin +1.58, recurrent +1.36, robustness
  variations +1.16 to +1.42; DINOv2 +0.23 to +0.96.
- *Control pairs.* H2 − visible-area gate: stub − gap stub +1.42 [1.24, 1.61], arm − hand window +0.33
  [0.25, 0.40]; the visible-area gate's own pair effects are about 0 (−0.04, 0.00). This is S3(a)'s comparison
  on inner sources; the spec had said the visible-area model would not be run on the controls before the
  evaluation, and an amendment (spec §8, §10, 11 November 2026) records that it now has been.
- *Over-driven shares.* Full body 0.09 (H2 OpenCLIP), 0.20–0.24 (H2 DINOv2), 0.00–0.12 (H0, H1); silhouette
  0.00 in every H2 configuration.

No setting is changed in response. The records stay on CREMI (`output/model/rehearsal/`, 690 MB) and are
deleted if storage is needed (plan §5); the scored `rehearsal.json` is kept on the Mac and CREMI.

### 6.26 Held-out evaluation: result (11 November 2026)

Run once with the frozen code (spec §8, §10; tag `freeze-2026-11-11`): `scripts/cremi_evaluate.sh` on six lab
PCs, 3,220 records, 0 failures, all written at commit `3e689fd` with the frozen hashes; scored once
(`run_evaluation.py score`, 32 min on `joe`). `output/model/evaluation/result.json`, SHA-256 `d7430f65…aecbe4`
([validation](validation.md)); a copy, with the figures and tables of `analysis/report_figures.py`, is in
[`docs/evaluation/`](evaluation/). Values are estimates [95% hierarchical-bootstrap interval], z units, 200
instances (20 held-out sources × 10 initialisations), OpenCLIP spiking network, readouts as simulated unless
stated. Human intervals (participant z): Δ(DH)/Δ(FB) −0.10 [−0.67, 0.35]; Δ(UL)/Δ(FB) 0.77 [0.34, 1.78].

**Decision rule (spec §5.2): met.** H2 meets P1, P2, P3, S1, S2 and S3 with OpenCLIP, and P1 with both DINOv2
encoders; the verdicts are the same under the three analyses (as simulated, over-driven removed, maximum).
Of these, P1, P3, S1 and S3(b) were built in, the full-body half of P2 calibrated and S3(a) previewed
([criteria-status](criteria-status.json)); the evaluation's informative content is the upper-limb half of P2
and S2, and the comparison models.

**(a) Upper-limb transfer, the one blind prediction: met.** In the words fixed before the evaluation (report
skeleton, A5): "On held-out sources the network's FDI readout facilitated for the upper limb (Δ(UL) = 1.54
[1.34, 1.73]) at a ratio to the full body of 0.96, inside the human interval [0.34, 1.78]: the full-body
mapping transfers to the upper-limb image. Because the upper limb shares most of its pixels with the full
body, this is the expected direction, and its size is the informative part." Δ(FB) = 1.61 [1.32, 1.86];
ratio 0.91 (over-driven removed) and 0.95 (maximum); no upper-limb instance is over-driven (full body 8.5%).
The ungated network transfers the same way (Δ(UL) 1.32 [1.15, 1.48], ratio 0.96): H2's gate is open on the
upper limb (a = 1), so the transfer is a property of the trained network, not of the gate.

**(b) Necessity of the gate under the two training diets.** The fixed sentence that applies is "The gate adds
to C_FDI under both training diets (1.09 [0.95, 1.24]; 1.95 [1.72, 2.16])." The criteria show how differently
it does so. Trained on full bodies, the ungated network already meets P1, P2, P3 and S2 (C_FDI 0.46 [0.25,
0.67], Δ(UL)/Δ(FB) 0.96) and fails only S1: its detached-hand ratio, 0.66, is above the human interval. The gate
is necessary for S1 alone. Trained on all displays, the ungated network facilitates more for the detached hand
than for the connected displays (ratio to their mean 1.18), fails P1, P3 and S1, and needs the gate for all three. On training sources
the two ratios were 0.53 and 1.14; the ordering holds on held-out sources.

**(c) Continuity gate against visible-area gate.** "On the paper's three displays the visible-area gate meets
the same criteria as H2 (P1, P2, P3, S1, S2). On the matched controls, where area is equal and only connection
differs, H2 exceeds it by 1.41 [1.23, 1.60] (stub − gap stub) and 0.35 [0.27, 0.42] (arm − hand window). This
separation was effectively known before the evaluation (H2's control predictions were positive in 20 of 20
unseen training sources, and at c = 0 the visible-area gate gives both pair members nearly the same gate); it
shows that the two accounts make different predictions, which only human data on the controls could decide."
The visible-area gate's upper-limb ratio is lower (0.67) but inside the human interval.

*Note, 28 December 2026.* The quoted sentence was fixed before the evaluation and is kept. Its "only connection
differs" is too strong: the window pair also differs in visible forearm, and the stub pair in the position of the
segment. In the declared controls comparison, the connected and disconnected members are therefore matched in
visible area, not in every other cue.

**Other models on the paper's displays (OpenCLIP).**

| Model | Human data used | C_FDI | Δ(UL)/Δ(FB) | Δ(DH)/Δ(FB) | Criteria not met |
| --- | --- | --- | --- | --- | --- |
| H2, attachment gate | c fitted to S1 | 1.56 [1.34, 1.75] | 0.96 | 0.01 | none |
| Ungated network | none | 0.46 [0.25, 0.67] | 0.96 | 0.66 | S1 |
| Visible-area gate | c fitted | 1.36 [1.18, 1.53] | 0.67 | 0.04 | none |
| H2-learned (forearm prediction) | c fitted | 1.17 [0.86, 1.48] | 0.98 | 0.02 | none |
| H4, own-body familiarity | c fitted | 0.82 [0.59, 1.03] | 0.20 | 0.03 | S2 |
| H2 at c⁺ (upper end of the fit) | c⁺ | 0.82 [0.64, 1.00] | 0.96 | 0.44 | S1 |
| H0, hand only | none | 0.01 [−0.04, 0.06] | 1.00 | 1.00 | P1, P3, S1 |
| H1, salience | none | 0.98 [0.62, 1.26] | 0.96 | 0.28 | none |

H1, which uses no human data, also meets every criterion with OpenCLIP and with DINOv2 summary (with DINOv2
mean patch it fails S2, ratio 0.27). On the paper's displays, then, the criteria do not single out
attachment: the visible-area gate, the learned attachment estimate and low-level salience pass as well. The
tests that separate H2 from these are S3(b) (H2 − H0: 1.55 [1.33, 1.75]) and S3(a) on the controls, both
built in or previewed. H4 fails only through its weak upper-limb transfer.

**(d) Robustness.** "With both robustness encoders P1 holds (DINOv2 summary: all met; DINOv2 mean patch: P1,
P2, P3, S1 met, S2 undetermined, S3(a) not met); the result is encoder-independent for P1. 13 of 13 comparison
configurations agree with the primary verdicts on P2 and S2; the exceptions are none. Removing reference 17,
restricting to healthy networks and omitting trimming do not change the verdicts; using the rectangle detached
hand does not change H2's OpenCLIP verdicts but removes the gate's contribution and changes the DINOv2
verdicts (below)." Details:
- *Encoders.* DINOv2 summary: H2 C_FDI 1.01 [0.71, 1.31], Δ(UL)/Δ(FB) 1.10; necessity 0.26 [0.17, 0.35]; the
  ungated network meets every criterion too, as on training sources; 24.5% of upper-limb instances over-driven,
  verdicts unchanged under both treatments. DINOv2 mean patch: C_FDI 0.57 [0.41, 0.73]; S2 ratio 0.62 as
  simulated but 0.34 with over-driven readouts removed (the edge of the human interval), hence undetermined;
  S3(a) not met (stub − gap stub 0.01 [−0.03, 0.05]); necessity 0.05 [0.01, 0.08].
- *Comparison configurations* (H2, OpenCLIP): twin, recurrent, all-context, 0.5 ms and the nine robustness
  variations all meet P1, P2, P3, S1 and S2; Δ(UL)/Δ(FB) 0.85–1.15. The ungated network fails S1 in all of
  them except lr 3e-4 (ratio 0.33, inside the interval), and P1 and P3 as well under all-context training; with
  τ_mem 40 ms its P1 is undetermined. The rate-based networks with the two DINOv2 encoders were trained and simulated
  but not scored: `run_evaluation.py` scores the comparison configurations for OpenCLIP only.
- *Repetitions* (OpenCLIP H2): without reference 17, Δ(UL) 1.54 [1.33, 1.75], ratio 0.97; healthy networks
  only, 1.53 [1.30, 1.74], 0.97; untrimmed, 1.45 [1.26, 1.62], 0.96; all verdicts unchanged. Rectangle
  detached hand: H2 meets every criterion it is scored on, but H2 and the ungated network give the same
  C_FDI (1.00 [0.82, 1.17]; necessity 0.00 [−0.02, 0.02]) and a detached-hand ratio of 0.24: with the
  rectangle, the network's weak response to the detached hand, not the gate, carries the contrast. With both
  DINOv2 encoders the rectangle session fails P1 and S1.

**Reading.** The pre-specified decision rule is met, and the one blind prediction, upper-limb transfer at a
human-like ratio, holds with every encoder and configuration except DINOv2 mean patch, where it is
undetermined. The result says less about attachment than the verdicts suggest: the upper-limb transfer does
not involve the gate; the gate is necessary only for the detached-hand ratio under full-body training; and
models without an attachment mechanism (salience H1, visible area) meet the same criteria on the paper's
displays. The model reproduces the human pattern; the paper's displays cannot say whether it does so because
of attachment. The matched controls make that distinction, and they have no human data.

No setting is changed in response; nothing is re-run. Analyses beyond those declared go into
`result_exploratory.json` and are labelled exploratory (final-phase plan, block D).

### 6.27 EXPLORATORY: every model on the matched controls (11 November 2026, after the evaluation)

**Not declared before the freeze.** The evaluation scored the control pairs only for H2, the ungated network
and the visible-area gate (S3(a)). `analysis/exploratory_controls.py` reads the same stored evaluation records
(no simulation) and summarises the controls for every model, with the evaluation's bootstrap; it reproduces
the declared values for those three models exactly (per-display effects and H2 − visible-area differences, all
encoders and analyses). Output `result_exploratory.json`, figure and table in [`docs/evaluation/`](evaluation/).
No criterion, verdict or decision is computed. Within each pair the visible area is matched and the
connection to the arm differs; the window pair also differs in visible forearm and the stub pair in segment
position. No human data exist for these images.

Pair differences of the FDI movement effect, OpenCLIP, held-out sources, as simulated:

| Model | Stub − gap stub | Arm window − hand window |
| --- | --- | --- |
| H2, attachment gate | +1.36 [1.18, 1.55] | +0.35 [0.26, 0.44] |
| H1, salience | +0.78 [0.54, 1.02] | −0.01 [−0.02, 0.01] |
| Ungated network | +0.55 [0.44, 0.65] | −0.03 [−0.08, 0.02] |
| H2 at c⁺ | +0.74 [0.59, 0.88] | +0.01 [−0.06, 0.09] |
| Visible-area gate | −0.05 [−0.13, 0.02] | +0.00 [−0.08, 0.09] |
| H2-learned | −0.05 [−0.14, 0.04] | +0.04 [−0.05, 0.13] |
| H4, familiarity | −0.05 [−0.14, 0.03] | +0.04 [−0.05, 0.13] |
| H0, hand only | −0.01 [−0.08, 0.05] | −0.02 [−0.08, 0.04] |

- **Only H2 predicts a difference on both pairs.** The arm-window pair is the cleanest test: H2 predicts +0.35
  and every other model about 0. On the stub pair, salience (H1) and the network without a gate also predict
  a smaller positive difference (the gap itself changes the image), so that pair separates H2 from them by size
  only.
- **The visible-area gate, H2-learned and H4 predict no difference because their gates are nearly closed on all
  four pair images** (mean gate values with OpenCLIP: visible area 0.03–0.06; learned forearm 0.00–0.01;
  familiarity 0.00–0.02; the learned and familiarity gates have c = 0 in 199 of 200 networks). They predict little facilitation for any of these images.
  H2-learned and H4 give identical values because both gates close the hand pathway the same way.
- **Training diet.** Trained on all displays, H2 predicts larger differences (+2.01, +0.69) and the network
  without a gate +0.70 and −0.13.
- **Encoders.** With DINOv2 summary, H2's difference appears on the window pair (+0.68) but not the stub pair
  (+0.03); with DINOv2 mean patch, on neither (S3(a) not met there in the evaluation).

**Reading.** A human experiment on these images would separate the accounts: attachment predicts facilitation
for the arm window over the hand window and for the stub over the gap stub; visible area, learned attachment
and familiarity predict neither; salience predicts only the stub difference. Exploratory, so a proposal for
future work, not a result of the pre-specified test.

## 7. H2 context pathway and criterion S3: decided 24 October 2026

The project owner delegated this decision to the assistant on 24 October 2026, asking for the
option that best matches the paper and is scientifically and academically sound. It is recorded
as a spec amendment (§1, §2, §5.2, §6.2, §7.2 and §10 of the spec).

**Context pathway: idealised forearm continuity (option a).** a is the forearm visible without a
break below the wrist line, in palm widths, capped at 1 (`model/context.py`): 1-px cross-sections
of the source's SAM-HQ forearm mask are counted from the wrist line until the first one that is
less than half visible; "visible" means the displayed pixel equals the full-body pixel and is not
black. Reasons:

1. **It matches the paper's manipulation.** The paper varies visual continuity between the hand
   and the body, and its detached hand is cut at the wrist; the missing-wrist control follows
   Tieri et al. (2015). Continuity at the wrist is the variable the paper manipulates.
2. **It measures connection, not amount.** A visible segment after a gap does not count (tested),
   so the matched pairs are separated by connection alone, while their area is equal.
3. **It is parsimonious and transparent.** It has no learned parameter, uses only the displayed
   pixels and the hand's own geometry (never a condition label), and is identical across the 24
   appearance variants of every source (checked on all 480 families). The cap of one palm width is
   the forearm length of `hand_stub`, which the frozen spec already treats as an attached arm.
4. **Option b offers no gain in validity.** A learned arm detector would be trained with the same
   segmentation masks, so it is not more autonomous; it would add a model with its own architecture
   and training choices, require new OpenCLIP patch-token extraction, and its output on these
   displays is expected to be the same forearm-presence signal.

Measured values (mean over 20 sources; `data/context_continuity.json`):

| Display | FB | UL | DH | DH rectangle | Stub | Gap stub | Arm window | Hand window | Scrambled | Occluded wrist |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| a | 1.00 | 1.00 | 0.00 | 0.80 | 0.99 | 0.00 | 0.99 | 0.00 | 0.15 | 0.00 |

Consequences, stated before any model result:

- The values agree with every H2 prediction declared in spec §7.2 except the archive rectangle,
  which shows 0.80 palm widths of forearm (0.50–1.00 by source); its declared prediction is
  corrected in the spec. H2 therefore predicts that the rectangle sensitivity analysis will show
  little of the FB/UL vs DH contrast, which is a prediction, not a failure of the design.
- The occluded wrist gets a = 0: a pixel-continuity estimate cannot complete an arm behind an
  occluder. H2 thus predicts no facilitation there; the spec declared no prediction.

**Gate: one parameter.** g = c + (1 − c)·a. The frozen spec allows at most two parameters, but a
single human ratio cannot identify two (a slope and a midpoint): intermediate displays such as the
scrambled view would then depend on an arbitrary choice. With one parameter, the gate is linear in
continuity, and c, the residual gain of a fully disconnected hand, is fitted on training sources
to the human ratio Δ(DH, FDI)/Δ(FB, FDI) = −0.10. The ungated network's detached-hand movement effect is expected to
be positive (Gate 1 transfer gains for the detached hand are 1.24–1.75, so the movement moves the
silhouette along the full-body readout axis at least as much as the full body), and the gate scales
it towards 0 as c falls, so the fit is expected to reach c = 0. H2 then effectively uses no human data
beyond the bound; the fitted value is reported. (*Checked on 9–10 November 2026, §6.19: the fit did reach
c = 0, but the premise was wrong: the ungated detached-hand effect is half the full-body one with OpenCLIP
and near zero with DINOv2.*)

**Criterion S3.** A low-level gate fitted to the same human ratio could match it through visible
area alone, since the detached hand shows far less of the image. S3(a) as frozen would then reject
H2 almost by construction, while the human data (FB, UL, DH, where continuity and visible area
change together) cannot tell the two accounts apart. S3 is therefore amended: (b), the hand-only
version, is kept as written; (a) replaces the context estimate by the global visible-area fraction
with the same gate refitted, and H2 must exceed it on **both** matched control pairs, where area is
equal and only connection differs. Whether the low-level model meets P1 is reported.

**What H2's success will and will not show.** Because a = 1 for FB and UL and 0 for DH, H2's fit to
the robust human pattern is largely built in once the network transfers the movement mapping from
full body to upper limb. Stated per criterion (added 24 October 2026, before any evaluation):

| Criterion | For H2 | What can still fail |
| --- | --- | --- |
| P2, full body | Trained (the auxiliary task) | Only the readout (checked by the readout-facilitation criterion, §6.5) |
| P1, S1 | Close to built in: with c ≈ 0 the gated detached hand has no visuomotor input, so Δ(DH) ≈ 0 | Only through Δ(UL) and Δ(FB) |
| S3(b) | Built in: H0's contrast is 0 by construction | Only through P1 |
| P2, upper limb; S2 | **Not built in**: the full-body mapping must transfer to the upper-limb features, whose movement direction has cosine ≈ 0.5 with the full-body one (Gate 1 R7) | Transfer too weak or too strong; readout out of range |
| S3(a) | **Not built in**: the two pair members get equal low-level gates and different H2 gates by construction, but H2 exceeds the low-level model only if the full-body mapping also responds to the movement in the stub and arm-window displays, whose movement directions are nearly orthogonal to the full-body one (cosine 0.05–0.25, R7) | Δ(stub) or Δ(arm window) not above 0 |
| P3, encoders | Not built in | Unstable optimisation; encoder-dependent transfer |

The informative tests are therefore S2, the upper-limb half of P2, the control-display transfer that
S3(a) requires, P3, agreement across the three encoders, and the comparison with the ungated network,
H0 and H1. The ungated network is the reference for necessity: if it already reproduced the human
pattern, the gate would not be needed. A positive result supports the claim that a wrist-continuity
gate on a learned visuomotor mapping is sufficient for the human pattern and distinguishable from a
visible-context account in its control predictions. Because the gate is computed from segmentation
masks rather than learned from the image, it does not show how such a signal could arise from vision,
and it does not show that humans use continuity rather than visible context (spec §1).


### 7.1 Learned context pathways (declared 25 October 2026, before any gate value is computed)

Requested by the project owner to address the hand-designed gate. In these stimuli, attachment and the
paper's condition coincide by design (full body and upper limb show the forearm, the detached hand does
not), so **any** correct attachment estimate gives the same gate for the three paper displays; the main
pattern stays partly built in for every attachment model. Two learned pathways are therefore added, with
different roles. Neither uses a condition label, the paper's display names, MEP analogues or human data;
both are fitted per outer fold on the fold's 19 training sources only, and applied, like H2's gate
(g = c + (1 − c)·m, c fitted by §6.6), to the trained H2 networks at evaluation (no new training).

**H2-learned, attachment learned by forearm prediction.** A self-supervised predictor learns, from
full-body images only, what the forearm just below the wrist looks like given the hand:

- Geometry from each source's hand landmarks (the controls' geometry: wrist point, hand axis, palm
  width P). Hand window: 0 to 1.5 P along the axis from the wrist towards the fingers, ±0.75 P across,
  sampled at 24 × 24 luminance. Forearm band: 0 to 1 P below the wrist line, ±0.5 P across, 16 × 16.
- Predictor: ridge regression from the hand window to the forearm band, fitted on the static and
  movement full-body frames of the 19 training sources; the ridge penalty is chosen from
  {10⁻², 10⁻¹, …, 10⁴} by leave-one-training-source-out prediction error.
- Match of a display (static frame): its prediction error e (mean squared difference between the
  predicted and the displayed band). Calibration: the leave-one-training-source-out errors of the
  full-body static frames, E. **m = min(1, 2 · P(E ≥ e))**: 1 for a display predicted at least as well
  as the median full-body view of an unseen person, falling to 0 for a display predicted worse than
  every one.
- What it adds over the rule: the continuity signal is learned from seeing a connected body and read
  from the displayed pixels, not defined by segmentation; on the controls and on unseen hands its
  values are not given by construction. Expected for the paper's displays: m(FB) = m(UL) (identical
  pixels in the band), m(DH) ≈ 0 (black band).

**H4, own-body familiarity (competing hypothesis).** A context gate that measures how much the whole
display resembles the observer's own first-person body view, learned from full-body images only:

- Features: the network's own encoder input (each encoder separately), standardised on the training
  sources' full-body static frames (each refit leaves out the same sources as the model).
- Model: principal components of the 19 training sources' full-body static frames, as many as explain
  90% of their variance; distance d = Euclidean norm of the whitened component scores.
- Calibration as above: E = leave-one-training-source-out distances of full-body static frames
  (components refitted without the source); **m = min(1, 2 · P(E ≥ d))**.
- It tests whether a generic own-body prior, rather than attachment, can produce the human pattern. It
  is not built in: Gate 1 found the upper-limb features far from the full-body ones (R6), so H4 is
  expected to give the upper limb a low gate and to fail S2 (upper limb ≈ full body in humans); if so,
  that is evidence against a familiarity account.

Under this calibration a full-body view of an unseen person gets m = 0.75 on average (1 for the half
that is at least as typical as the median, then falling evenly), so both pathways also weaken full-body
facilitation somewhat; this follows from the declared rule and applies to every display alike.

Both are scored with every criterion of spec §5.2 and reported with H0, H1 and the ungated network;
neither replaces the primary model. Their gate tables are computed and recorded before any evaluation
(they are properties of the displays, not results).

**Gate tables (computed 25 October 2026 after the definitions above were committed to the text, before
any evaluation; `model/learned_context.py`, `output/learned_context/`).** Mean m of each held-out
source's displays (static frames), averaged over the 20 folds:

| Display | FB | UL | DH | DH rectangle | Stub | Gap stub | Arm window | Hand window | Scrambled | Occluded wrist |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Rule a (§7, for comparison) | 1.00 | 1.00 | 0.00 | 0.80 | 0.99 | 0.00 | 0.99 | 0.00 | 0.15 | 0.00 |
| H2-learned (forearm prediction) | 0.69 | 0.69 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 |
| H4, OpenCLIP | 0.68 | 0.15 | 0.00 | 0.01 | 0.00 | 0.00 | 0.01 | 0.02 | 0.00 | 0.10 |
| H4, DINOv2 summary | 0.71 | 0.39 | 0.00 | 0.09 | 0.00 | 0.00 | 0.02 | 0.02 | 0.09 | 0.34 |
| H4, DINOv2 patch mean | 0.70 | 0.02 | 0.00 | 0.00 | 0.00 | 0.02 | 0.00 | 0.00 | 0.00 | 0.02 |

Ridge penalties chosen per fold: 0.01, 10 or 100; H4 kept 13–15 principal components.

- **H4** behaves as expected: the upper limb is far less familiar than the full body, so H4 predicts
  much weaker upper-limb facilitation and is expected to fail S2.
- **H2-learned does not isolate attachment.** It agrees with the rule on the paper's displays, but it
  also rejects the connected controls (stub, arm window) and the archive rectangle, which show a
  forearm below the wrist: the predictor learned the whole full-body scene in the band (the desk
  around the forearm included), and any display that differs from a full-body view there, even with a
  connected arm, is predicted worse than every full-body view of an unseen person. Its control
  predictions therefore differ from H2's, and it is expected to fail S3(a) on the stub pair.
- **The definitions are not changed after these values.** Narrowing the band or relaxing the
  calibration until the stub reads as connected would steer a model's control predictions towards the
  hypothesis. The result is reported as it is: a simple self-supervised continuity learner on pixels
  does not recover attachment from these images.

## 8. Validation of the methods (24 October 2026)

A review of every stage against the paper, the frozen spec and the code, made when the owner asked
for a general check before the network phase continues.

| Stage | Check | Result |
| --- | --- | --- |
| Stimuli and cohort | Hashes; Linux reproduction on CREMI; cross-machine encoder reproduction | All pass; Gate 1 features bit-identical on two GPUs |
| Image review | Independent raters | Not run (owner's decision); single unblinded review is a stated limitation |
| Human target | Published statistics reproduced; participant-level inference; five scales | Reproduced exactly; only `C_FDI`, Δ(FB) and Δ(UL) are robust; ADM exploratory |
| Gate 1 baselines and Addendum A | Method committed before data; all deviations logged; sensitivity | Reverse pattern robust (72/76 and 144/156 cells); exploratory analyses uncorrected, labelled as such |
| Trial simulator | Paper's Methods re-read against the code | Matches; assumptions listed in §2 (no inter-trial gap, fixation timing, variants as trials) |
| Encoder | Choice after seeing baselines | Least favourable encoder chosen, agreement across encoders required (spec amendment) |
| Network units | Synthetic test | Raw units amplified inputs about 110-fold; normalised before any training on image features |
| Fixation display | Health check on training sources | Encoded black frame out of distribution (FDI 45 Hz); presented as rest (§6.8) |
| Rest regulariser | Health check | Held only the mean of FDI and ADM; now per population (§6.8) |
| Readout normalisation | Against the deposit | Task trials only, as the deposited MEPs (§6.3) |
| Readout window | Dose-response in the second health check | Human 5–60 ms window cut through the model's 1–5-ms volleys; 0–55 ms from the probe (§6.9, spec amendment) |
| H2 gate | Identifiability | Two parameters not identifiable from one ratio; one parameter (§7) |
| H2 control predictions | Measured continuity on all displays | Agree with spec §7.2 except the rectangle (corrected) |
| S3 | Logic against H2 with a fitted gate | Would reject H2 by construction; amended to the matched-control comparison (§7) |
| Muscle specificity | Training objective | Built in by the ADM regulariser; ADM results exploratory (§6.2) |
| Development rule | Code paths | Health checks use training sources only; no held-out contrast is computed before the evaluation |
| **Readout validity** (pre-training validation, §6.10) | Probe readout on trained full-body trials | Did not register the trained response (−0.47 spikes): motor population over-driven (26 Hz), then heterogeneous; corrected by observation without execution and homogeneous pools; facilitation +4.9 to +6.1 spikes |
| Paper's preprocessing | Methods re-read for every step | Background-EMG exclusion and ± 2 SD trimming had not been mirrored; added (§6.3, spec amendment) |
| Necessity of the gate | Comparison models | No model isolated the gate; ungated network added (§6.6) |
| What is built in | Each criterion against H2's construction | P1, S1, S3(b) and P2 (full body) are close to built in for H2; S2, P2 (upper limb), S3(a) and P3 are not (§7) |
| Network memory | Time constants | Feedforward state at the probe depends on the second frame only; sequence effects only in the recurrent variant (§6.4) |
| Health criteria | Code against §6.5 | "> 200 Hz" not computed and "silent" measured on one batch; task accuracy confounded by source offsets; corrected (§6.10) |
| Citations | Added references checked against the publishers' records | Fadiga et al. 1995, Kraskov et al. 2009, Vigneswaran et al. 2013 verified |

**Still to do before Gate 2:** the training campaign is finished (26 October 2026, §6.16; 2,016 of
2,400 networks healthy after the readout ranges were re-measured, §6.17); the rule for networks that
fail health is declared (§6.17); the evaluation simulator is built and its two modes agree (§6.18).
Done 26 October–9 November 2026: the criteria code, the fit of c and the Gate 2 checks (§6.19; Gate 2 met); the recurrent variant and the robustness variations trained, checked and fitted (§6.20–6.21); open: the 0.5-ms time step. Done 25 October 2026: the
non-spiking twin repaired (§6.14), the spinal readout tried and not adopted (§6.15), the learned
context pathways declared (§7.1).

**Next step after these (decided 25 October 2026; declared 8 November 2026 in §6.21 and the spec):** robustness
variations of the choices that have no literature value: visual layer 128 and 512 neurons (256 in
the primary), learning rate 3 × 10⁻⁴ and 3 × 10⁻³ (10⁻³), 6,000 updates (3,000), and the time
constants and time step already listed in spec §6.3 (10/40 ms and 2/10 ms; 0.5 ms). Each would run on
all 20 folds with 3 initialisations and be evaluated once with the primary model. They are to be
declared in the spec before the evaluation is opened.

## Change log

| Date | Change | Reason |
| --- | --- | --- |
| 24 Oct 2026 | Draft: trial simulator and input rules fixed; encoder proposal | Start of the model phase |
| 24 Oct 2026 | Encoder decided: option A (OpenCLIP primary, DINOv2 robustness, amended decision rule) | Project owner's decision; spec amendment |
| 24 Oct 2026 | Network, training, probe, health criteria and H0/H1 fixed (§6) before any training; H2 context pathway and S3 raised as an open decision (§7) | Start of network construction |
| 24 Oct 2026, before any training on image features | Input units normalised (constant input x → membrane x), noise defined by a resting membrane SD of 0.1 θ, initial biases 0.8 / 0.6, probe kept as a raw 1-ms current | The declared constants were in snnTorch's raw units, where a constant input is amplified about 110-fold: in a synthetic test the visual layer fired at about 600 Hz. After the change, rates were 14–27 Hz (visual) and 5 Hz (motor rest) |
| 24 Oct 2026, after the first health check, before any evaluation | Fixation presented as rest; rest rate per population; CPU checkpoints; readout z-normalisation over task trials; training per hypothesis (§6.6, §6.8) | Health check on training sources found the encoded black frame out of distribution (FDI 45 Hz at rest) and FDI silent on static frames |
| 24 Oct 2026 | H2 context pathway (forearm continuity), one-parameter gate, S3 amendment, rectangle correction (§7); validation review (§8) | Decision delegated by the project owner; spec amendment |
| 24 Oct 2026 | Readout window 0–55 ms from the probe (§6.9, spec amendment); second health check passes every criterion | The 5-ms window start cut through the model's synchronous volleys and made the dose-response non-monotone |
| 24 Oct 2026, before any evaluation | Pre-training validation (§6.10): observation without execution (rest 2 Hz, movement limit 5 Hz, rest trials), homogeneous motor pools, readout-validity criteria, AUC task criterion, visual criteria over all training sources, ± 2 SD trimming, readout range rule, ungated comparison, H0 standardisation, declared fit of c, H0/H1 training paths, campaign driver; §7 corrected and made explicit about what is built in (spec amendment) | The probe readout did not register the trained motor response, so P2 would have failed in every model for a measurement reason; the remaining items were gaps between the spec, the paper and the code |
| 24 Oct 2026, before any campaign run | Training made interruption-safe: checkpoint with optimiser and both random streams every 250 updates, resumed exactly (tested); results written atomically, report last; reconnecting launch command in `model/campaign.py` | CREMI lab PCs kill a user's processes when the SSH session closes and can be switched off; an interrupted run previously restarted from zero, and a run killed while saving could have left a damaged file counted as finished |
| 24–25 Oct 2026, before any evaluation (first campaign stopped after 3 networks) | Motor limits per trial, rest 1 Hz, movement 3 Hz; background criterion and readout range rule use each network's measured readout peak (§6.12, spec amendment) | The batch-mean limit let unseen sources drive the motor population past the readout's peak, where facilitation was not detected |
| 25 Oct 2026, during the campaign (no evaluation) | Stacked training (§6.13), about nine times faster; equivalence tested | One network at a time left the GPU waiting on instruction launches; the full design would have taken weeks |
| 26 Oct 2026, after the campaign (no evaluation) | Campaign health recorded (§6.16): 1,996 of 2,400 networks healthy; failures follow the inner source (over-driven or no transfer); no setting changed | Record before Gate 2; how failing instances enter the evaluation is to be decided before Gate 2 |
| 26 Oct 2026, before any evaluation | Excitability sweep extended to 0.6 and `readout_peak_found` criterion added; every campaign curve recomputed (§6.17): spiking ranges unchanged, twin ranges 14.1 → 15.7 Hz, 20 twins no longer over-driven (2,016 healthy) | The twin had not peaked in the 0.3 sweep, so its readout range was the end of the test, not a measured peak |
| 26 Oct 2026, before any evaluation | Networks that fail health (§6.17; spec §5.1, §6.4): none excluded for source-dependent failures; over-driven held-out displays counted only if a result holds both with them removed and at the readout maximum | Exclusion is never conservative; the over-driven readout is not measurable, so it is bounded both ways; every premise tested on all 2,400 networks |
| 26 Oct 2026, before any evaluation | Evaluation simulator (§6.18); trialwise and continuous modes agree on trained networks | Needed for every evaluation and for the fit of c |
| 26 Oct 2026, before any criterion, fit or Gate 2 check was run | Criteria code, fit of c under both treatments, Gate 2 checks, ADM readout range, learned pathways cross-fitted on training sources (§6.19, spec amendment) | Computable definitions needed; in-sample learned-pathway scores were not comparable with held-out ones |
| 8 Nov 2026, before any recurrent network was trained | Recurrent variant declared and built (§6.20): W_rec within V, initialised at 0, trained as §6.2; H2 OpenCLIP, 200 networks; Gate 2 selection rule (feedforward primary unless it fails Gate 2's conditions) | Planned in spec §6.3; Gate 2 selects the variant |
| 8 Nov 2026 (speed only) | The twin's rate table is copied to the GPU once instead of every millisecond | The twin's threshold search took 62 s instead of 3 s; values identical (threshold 0.0390625 both ways) |
| 8 Nov 2026, before any of them was trained | Robustness variations declared and built (§6.21): visual layer 128/512, learning rate 3 × 10⁻⁴/3 × 10⁻³, 6,000 updates, membrane 10/40 ms, synaptic 2/10 ms, 20 folds × 3 initialisations each; time step 0.5 ms on a subset, implementation pending | Decided 25 Oct (§8); to be declared before the evaluation |
| 9 Nov 2026, results on training sources (no evaluation) | Fit of c and Gate 2 checks recorded (§6.19): c = 0 in almost every network because a closed gate gives Δ(DH)/Δ(FB) ≈ 0, never −0.10; H0, H1 and H2 predictions distinct; 2,397 of 2,400 probe responses smooth (all primary-encoder networks); Gate 2 met, feedforward stays primary | Recorded before any evaluation; no setting changed |
| 9 Nov 2026, before any recurrent fit | Recurrent mode check passed (§6.20): trialwise mode used for recurrent networks | Rule declared 8 Nov; the check decides the mode |
| 9 Nov 2026, results on training sources (no evaluation) | Recurrent and robustness campaigns finished; health, recurrence measure and fit of c recorded (§6.20, §6.21): c = 0 throughout | Recorded before any evaluation; no setting changed |
| 10 Nov 2026, training-source results already recorded (no evaluation) | Independent review ([review](independent-review.md)): ungated results recorded (§6.19); necessity test, criteria on readouts as simulated, sensitivity value c⁺, statement of the criteria informative for H2 (§6.19a, spec amendment); treatments of over-driven cells renamed a sensitivity analysis; stacked training described as the same procedure, not identical networks (§6.13); 18 training sources per network stated (§6.2) | The review found the primary criteria built in for H2, the gate probably unnecessary for the main contrast, the evaluation largely previewed on inner sources, and c not identified. No setting changed |
| 10 Nov 2026, before any evaluation | Evaluation driver `model/run_evaluation.py` with a freeze lock (§6.22); rehearsed on inner sources, reproducing stored Gate 2 predictions | Review finding F10: no program assembled the criteria into the decision, and the held-out guard was an argument |
| 10 Nov 2026, before any all-context network was trained | All-context training ablation declared and built (§6.23): three displays in training, 60 networks, OpenCLIP | Listed as exploratory in the spec without a procedure; the ungated results make it the direct test of a training-distribution explanation |
| 10 Nov 2026 (provenance only) | Every new health report, fit, Gate 2 and evaluation record carries the hashes of the model code and the commit (`train.provenance`); the Gate 1 feature manifest and the learned gate tables are pinned in `config/analysis.json` and checked at load | Review finding F15: outputs could not be tied to the code that made them |
| 10 Nov 2026, before any 0.5-ms network was trained | Time step 0.5 ms implemented (§6.21): durations and rates expressed in time throughout the trainer, health check, probe and evaluator; 1-ms results bit-identical on stored networks | Declared on 8 November with its implementation pending |
| 10 Nov 2026, results on training sources (no evaluation) | All-context ablation trained, checked and fitted (§6.23): ungated ratio 1.14 against 0.53, so the primary network's weak detached-hand response is a training-distribution effect; 0.5-ms subset trained, checked and fitted (§6.21): c = 0, health as the primary, readout ranges shift with the step | Recorded before any evaluation; no setting changed |
| 11 Nov 2026 (reporting only, no evaluation) | `run_evaluation.score_analysis` also writes each model's 12 mean cells with their hierarchical-bootstrap intervals (`cell_summary`), for the report's human-vs-model figure; `analysis/report_figures.py` reads them | Final-phase plan A1. Descriptive: no criterion, verdict or decision reads them; the existing evaluation tests pass unchanged |
| 11 Nov 2026, before any evaluation | Ablation table declared (§6.24): which configurations and `result.json` fields each ablation compares; final frame vs sequence stated as null by construction | Final-phase plan B1; no training, statistic or criterion added |
| 11 Nov 2026, code fault found by the rehearsal (training sources) | `network.unregister`: each network's snnTorch neurons are removed from snnTorch's class-level registry (`SpikingNeuron.instances`), which kept every network a process had built in GPU memory (about 10 MB per network). In the rehearsal 411 of 3,220 networks ran out of GPU memory, all late in the run; with the fix a process's memory no longer grows | Memory only: the registry is never read by this project, so no computed value changes (the failed runs are simply rerun). The 14 fits of c that ran out of GPU memory on 8 November were probably the same fault. Test `test_network.Memory` |
| 11 Nov 2026, freeze (no held-out source or upper-limb display simulated) | `config/freeze.json` written on CREMI by `run_evaluation.py freeze`: hashes of 23 files (model code, human-target code, spec and configuration, continuity table, human ratios, feature manifest, learned-gate tables); tag `freeze-2026-11-11`. Dates in `run_evaluation.py` and §6, §6.22 updated to the moved freeze | Spec §8 Gate 2 record and §10 freeze row. From here on, a change to any listed file stops the evaluation (fault rule of the final-phase plan) |
| 11 Nov 2026, held-out evaluation | Run once on six lab PCs and scored once (§6.26); decision rule met. `scripts/cremi_evaluate.sh` added (outside the frozen files) | Spec §8; no frozen file changed, nothing re-run |
| 11 Nov 2026, after the evaluation (exploratory) | `analysis/exploratory_controls.py`: every model on the matched controls from the stored records (§6.27) | Final-phase plan block D: undeclared analyses go into `result_exploratory.json`, labelled exploratory; reproduces the declared S3(a) values exactly |
| 28 Dec 2026, wording only (no analysis run) | Header brought up to date; superseded entries marked (§6.1 twin, §6.18 recurrent mode); §6.26: reference of the 1.18 ratio, ungated P1 with τ_mem 40 ms, unscored DINOv2 rate-based networks, dated note on the control pairs; §6.27: what differs within each pair | Repository check before the final report. No number, setting or verdict changed |
