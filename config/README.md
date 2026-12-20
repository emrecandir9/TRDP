# config/

Settings and records that the code reads. Their hashes tie the code to its inputs, so change them only
through the step that writes them.

| File | Contents | Written by |
| --- | --- | --- |
| `recipe.json` | Image generation recipe: source hashes, desks, seeds, white balances, prompts, render settings, pinned models, silhouette hashes | Stimulus production |
| `analysis.json` | Cohort, OSF file hashes, human-target settings, published statistics to reproduce, spec hash, control settings, model decisions, and the dated list of spec amendments | The analysis spec and its amendments |
| `freeze.json` | SHA-256 of the 23 files the held-out evaluation depends on (model code, human target, spec, features manifest, training-source outputs) | `python model/run_evaluation.py freeze` (tag `freeze-2026-11-11`) |

`model/run_evaluation.py` refuses to simulate held-out sources unless every file in `freeze.json` still
has its recorded hash. `tests/test_spec.py` checks `docs/analysis-spec.md` against the hash in
`analysis.json`.
