# analysis/

The human target, the training-free image baselines (Gate 1 in the docs), and the tables and figures of
the evaluation. Run the scripts from the repository root.

| File | What it does | Output |
| --- | --- | --- |
| `human_target.py` | Participant-level MEP target from the unchanged OSF deposit: cell means, contrasts with paired bootstrap intervals, ratios, questionnaire comparison, refit of the paper's mixed models (CPU) | `output/human_target/` |
| `features.py` | Renders every condition image; low-level statistics, DINOv2 and OpenCLIP features (GPU) | `output/features/` |
| `baselines.py` | Movement signal, leave-one-source-out decoding and latent-space analyses ([docs/baselines.md](../docs/baselines.md)) | `output/baselines/` |
| `baseline_figures.py` | Figures for `docs/baselines.md` | `docs/figures/baselines-*.png` |
| `handview.py` | The same baselines through a fixed window around the hand (`extract` on GPU, then `analyse`, `figure`) | `output/handview/`, `docs/figures/baselines-handview.png` |
| `report_figures.py` | Tables and figures from the evaluation's `result.json` | `docs/evaluation/` |
| `exploratory_controls.py` | Exploratory, after the evaluation: every model's predictions on the matched controls | `docs/evaluation/controls_all_models_exploratory.*` |

Order: `human_target.py`, `features.py`, `baselines.py`, `baseline_figures.py`. After the evaluation:
`report_figures.py`, then `exploratory_controls.py`.
