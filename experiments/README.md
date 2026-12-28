# experiments/

An exploratory, unsupervised STDP comparison model on the index-finger dataset. Everything in this folder
was run after the freeze (`freeze-2026-11-11`) and after the held-out evaluation was scored. None of it
enters the frozen evaluation, its criteria or its result. Nothing outside this folder was changed.

This folder ports the unsupervised STDP model from the thumb dataset (TRDP2) to this repository's
480-family index-finger dataset. It reads the frozen image features unchanged
(`output/features/features.npz`, manifest hash as in `config/freeze.json`) and compares the model with
the frozen evaluation at commit `9468224`.

The full write-up is [`report/report.md`](report/report.md); its PDF build is not in Git. The final project
report ([`../report/main.pdf`](../report/main.pdf)) summarises this work as exploratory.

## Main results

| Question | Result | Report |
|---|---|---|
| Does the thumb result carry over? | Yes: with the 8-component DINOv2 front end, the gated circuit matches 10.65/11 Table 2 verdicts, 14.5/18 Fig. 2 / Table 3 verdicts and 9.6/10 ratio contrasts | §3 |
| The repository's §5.2 criteria | 5 of 6 met (P1, P2, P3, S1, S2). S2 ratio UL/FB = 0.90 (H2: 0.96; human 0.77 [0.34, 1.78]) | §4 |
| Matched controls, S3(a) | Fails, like H2-learned and the visible-area gate. The STDP attachment evidence tracks visible arm, not connection | §5 |
| Is the context signal needed? | Yes: with the old 128-component front end, the DH ratio is 0.71 and S1 fails (ungated network: 0.66) | §6 |
| Noise calibrated to the paper's trials | The paper's pooled mixed model gives 34.5–67.5 % false positives on null display comparisons. Under a calibrated paired test, 4 of 18 Fig. 2 / Table 3 effects hold; the model reproduces 3.88 of 4 and 12.7 of 14 nulls | §8 |
| Questionnaire as a second target | Ratings put UL with DH; MEPs put UL with FB. Individual ownership does not predict individual facilitation | §9 |
| Foveated (hand-centred) input | Still fails both control pairs. The two images of each pair can be told apart linearly (AUC 1.000), but no learner trained on the three paper displays picks it up | §10 |

The open questions for discussion are listed in §11 of the report.

## Layout

```
code/
  stdp_min.py, motor_pool.py,         STDP network, motor pool, spike encoding, paper statistics
  encode_grf_latency.py, paper_stats.py   (shared with the thumb project, unchanged)
  replication/
    common.py, e3_session.py          thumb session and analysis code, reused unchanged
    out/e3_*.json                     thumb results, read only by report/figures.py (Fig. 1)
  replication_index/                  the index port
    common_index.py                   loads this repository's frozen features
    e1_index.py, summarise_e1.py      E1: front-end sweep, 20 leave-one-source-out folds x 2 seeds
    e2_index.py                       E2: 32 gender-matched virtual participants
    e3_index.py                       E3: simulated sessions scored against the paper's targets
    controls_index.py                 noise-free predictions on every display, controls included
    score_emre_criteria.py            this repository's §5.2 criteria applied to the STDP model
    calibrate_noise.py, check_noise.py,
    e4_human_noise.py, score_paired.py   noise calibration from the paper's trials (report §8)
    q_target.py                       questionnaire as a second target (report §9)
    timing.py                         timing helper
    fovea/                            foveated encoding (DESIGN.md + its hash, written before the runs)
      common_fovea.py                 shared loading and foveation code
      e1_fovea.py, eval_fovea.py,
      probe_fovea.py, transfer_fovea.py
      out/                            foveated results (JSON)
    out/                              all other results: JSON summaries, participants_*.npz, logs/
report/
  report.md                           the write-up
  figures.py, fig1–fig6 *.png         figures, rebuilt from the saved results
```

The report's "Files and sources" section gives the paths on the lab machines where the runs were made. Here,
`snn-code/` is `code/`, and `TRDP_index/TRDP` is the repository root.

## Reproducing

The base environment is enough (`requirements.txt`: numpy, pandas, scipy, statsmodels, scikit-learn,
matplotlib). No GPU is needed. Run the scripts from `code/`:

```bash
cd experiments/code
python replication_index/e1_index.py --jobs 22
python replication_index/summarise_e1.py
python replication_index/e2_index.py
python replication_index/e3_index.py --variant v1 --hyp gated --reps 20
python replication_index/controls_index.py
python replication_index/score_emre_criteria.py
python replication_index/calibrate_noise.py
python replication_index/check_noise.py --reps 3
python replication_index/e3_index.py --variant v1 --noise human --g 0.465
python replication_index/e4_human_noise.py
python replication_index/score_paired.py --reps 50 --jobs 20
python replication_index/q_target.py
python replication_index/fovea/e1_fovea.py --jobs 20
python replication_index/fovea/eval_fovea.py --jobs 20 --reps 50
python replication_index/fovea/probe_fovea.py
python replication_index/fovea/transfer_fovea.py --jobs 20
python ../report/figures.py
```

The other E3 configurations that were run are listed in `replication_index/out/logs/e3_human_jobs.txt`,
and every `out/e3_*.json` name records its variant, hypothesis, g, noise and s. Each script's docstring
gives its options.

### Data needed

Not in Git, as for the rest of the repository:

- `output/features/` and `output/handview/` come from the data share (`04_embeddings.tar`). The fovea
  scripts check the hash of `output/handview/features.npz`.
- The scripts for report §8–9 read the unchanged OSF deposit (osf.io/473wg: `MEPs_amplitude.csv`,
  `Embodiment_Quesionnaire.csv`) from `data/human/`, the same place `analysis/human_target.py` uses.

If the data live elsewhere, set `TRDP_ROOT` to the folder that holds `output/` and `data/`, and
`TRDP_OSF_DEPOSIT` to the path of `MEPs_amplitude.csv`.

## Caveats

These are taken from report §12.

- The readouts are a noise-free gated-circuit rate, not the repository's spiking network. Only signs,
  ratios and interval tests can be compared; magnitudes cannot.
- P3 here counts participants (32), whereas the frozen evaluation counts initialisations. The S3(a)
  reference is a low-level STDP variant, not a refitted visible-area gate.
- The comparison uses the published tables in `docs/evaluation/`. Per-instance results were not in the
  share, so no paired test between the two projects was possible.
- The control pairs have no human data in either project.
