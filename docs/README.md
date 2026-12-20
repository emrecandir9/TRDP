# docs/

Specification, methods, results, reviews and approval records.

## Specification and methods

| File | Contents |
| --- | --- |
| `analysis-spec.md` | Endpoints, splits, models, success criteria, decision rule and the dated amendment log (hash-locked) |
| `model-method.md` | Network, training, health checks, fit of the gate, pre-evaluation checks, evaluation, and every intermediate result |
| `baselines.md` | Training-free image baselines (Gate 1): method fixed before the results, then the results |
| `controls.md` | Control stimuli: design, parameters, checks, figures |
| `detached-hand-silhouette.md` | Silhouette method, checks and residual defects |
| `rater-protocol.md` | Rater-validation protocol (prepared, not run) |
| `project-guide.pdf` | Illustrated stimulus method (written before the silhouette, the controls and the model) |

## Results

| Path | Contents |
| --- | --- |
| `evaluation/result.json` | Scored held-out evaluation (`model/run_evaluation.py score`) |
| `evaluation/tables.md` | Decision, criteria and effects in readable form (generated; do not edit) |
| `evaluation/*.csv` | `effects`, `criteria`, `robustness` and `over_driven` tables |
| `evaluation/cells.png`, `effects.png`, `diets.png`, `controls.png` | Evaluation figures (`analysis/report_figures.py`) |
| `evaluation/*exploratory*` | Exploratory, after the evaluation: every model on the matched controls |
| `figures/` | Figures of `baselines.md`, and review sheets of the controls and silhouettes |
| `criteria-status.json` | For each criterion and model: built in, calibrated, previewed or open |

## Review, audit and planning

| File | Contents |
| --- | --- |
| `validation.md` | What was checked, the results, and what remains untested |
| `independent-review.md` | Independent review before the evaluation, the answers, and progress on its findings |
| `decision-audit.md` | What each design and analysis decision rests on, with verified references |
| `final-phase-plan.md` | Schedule and progress from the freeze to the hand-in |
| `push-times.json` | GitHub's record of push times, an external timestamp for the commit history |

## Approval records

These files are bound to the image hashes.

| File | Contents |
| --- | --- |
| `accepted-dataset.json` | Approval and hashes of all 2,880 archive PNGs |
| `accepted-silhouette.json` | Hashes of the 960 silhouette PNGs |
| `approval-receipt.json` | Acceptance scope and the known reference-17 clothing issue |
| `silhouette-approval.json` | Human approval of the silhouettes |
| `controls-approval.json` | Human approval of the controls |
| `480-family-review.pdf` | Local only: the original interactive review of the 480 families |

## Presentations

Both were updated after the held-out evaluation.

| File | Contents |
| --- | --- |
| `TRDP Study Progress.pptx` | Full deck with speaker notes (81 slides) |
| `TRDP Study Short Version.pdf` | Plain-language short version (24 pages) |
