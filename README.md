# Body Context and Motor Responses to a Seen Hand: Testing Frozen Image Encoders with a Spiking Network

Code, records and final report of a Tutored Research and Development Project (TRDP) by Sneha Chaudhary
and Muhammed Emre Candir, supervised by Prof. Cserey György Gábor and Balázs Rózsa.

The final report is [report/main.pdf](report/main.pdf).

## Background

Matamala-Gomez et al. (2025) recorded motor-evoked potentials (MEPs) from the first dorsal interosseous
muscle while participants in virtual reality watched an index finger move. The movement made the response
larger (facilitation) when the hand was connected to a full body or an upper limb, but not when the hand was
detached.

This project asks two questions:

1. Does this pattern follow from frozen image features and a mapping learned from full-body images, or does a
   model need an explicit signal that the hand is connected to the body?
2. Can the three displays of the study tell these explanations apart?

## What the project did

- Generated 480 image sets (24 appearance variants of 20 synthetic identities), each with a static and a
  movement frame for every display, and derived matched control displays from them.
- Recomputed the human effects from the study's public single trials, with participants as the unit.
- Measured whether untrained image features already show the human pattern.
- Trained spiking networks on frozen image features (OpenCLIP, with DINOv2 as a second encoder) and compared
  gates based on different cues. A gate scales the visual input to the motor populations. In the main model it
  depends on whether the forearm continues from the hand, computed from a segmentation mask.
- Fixed the analysis plan and success criteria in advance, hash-locked the code and inputs
  (`config/freeze.json`), and ran a single evaluation on held-out identities.
- After the evaluation, ran exploratory analyses: every model on the control displays, an STDP model
  (`experiments/`), and the statistics of the reference study's display comparisons.

## Main result

The three displays do not fully identify the cue a model uses.

- **Untrained features** show the reverse of the human pattern: the movement changes them most for the
  detached hand.
- **Upper limb.** The decision rule fixed in advance was met. With OpenCLIP, the network with the connection
  gate, trained on full-body images only, gave an upper-limb effect of 0.91–0.96 of its full-body effect (human
  ratio 0.77 [0.34, 1.78]). For this model, it was the only result on the main displays that was neither built in
  nor already known.
- **Detached hand.** With OpenCLIP at the primary settings, the network without a gate failed only here: its
  detached-hand ratio was 0.66, above the human interval. With DINOv2, or at a lower learning rate, the connection
  gate changed no verdict on the main displays.
- **Different gates, same criteria.** With OpenCLIP, gates based on visible area, a learned connection estimate or
  image change met the same criteria on the main displays as the connection gate.
- **Matched control displays (exploratory).** With OpenCLIP, only the connection gate predicted a difference on
  both control pairs. This did not hold with DINOv2.

What the result does not show:

- It does not show that the surroundings of the hand are used for the upper limb. The network without a gate gives
  the same ratio, and a model that sees only the hand gives a ratio of about 1.
- It does not show that a signal of connection is needed, or that attachment explains the human pattern.
- No human data exist for the matched control displays.
- A model readout is an analogy for an MEP, not a physiological equivalent.

### Names in the report and in the code

The report uses plain names. The code and the documents in `docs/` use the project's working names.

| Report | Code and documents |
| --- | --- |
| Connection gate (main model) | H2, attachment gate |
| No gate | ungated |
| Visible-area gate | visible area |
| Learned connection gate | H2-learned |
| Familiarity gate | H4 |
| Image-change gate | H1, salience |
| Hand-only model | H0 |
| Weaker connection gate | H2 at c⁺ |

The summary tables are in [docs/evaluation/tables.md](docs/evaluation/tables.md), and the method with
every intermediate result is in [docs/model-method.md](docs/model-method.md).

## Repository

| Folder | Contents |
| --- | --- |
| `analysis/` | Human target, image baselines, report tables, exploratory controls |
| `config/` | Generation recipe, analysis settings, freeze record |
| `data/` | Tracked metadata and hashes; images and OSF files are local only |
| `docs/` | Analysis spec, method, validation, review, evaluation results |
| `experiments/` | Exploratory STDP model on the same images, run after the evaluation |
| `model/` | Trial simulator, network, training, gate fit, evaluation |
| `report/` | Final report: LaTeX source, PDF, figures |
| `scripts/` | Stimulus generation, review, validation, audit |
| `tests/` | Unit and regression tests; those that need local data or a GPU skip without them |

Each folder has its own `README.md` with a file-by-file map.

## Setup

Python 3.12 or 3.13. Run all commands from the repository root.

```sh
./scripts/setup.sh review              # CPU environment in .venv
source .venv/bin/activate
python -m unittest discover -s tests   # 192 tests
```

Feature extraction, training and evaluation need a GPU and `requirements-model.txt` (PyTorch, CUDA 12.8).
Regenerating the stimuli needs `./scripts/setup.sh cuda` and an NVIDIA GPU with at least 12 GB free.

## Data

Git holds the code, configuration, metadata and documents. The images, the OSF deposit and the image
features stay local. To run the analyses, copy them from the project's local copy into these paths:

- `data/accepted/`, `data/accepted_silhouette/`, `data/sources/`, `data/inputs/` (images)
- `data/human/` (OSF deposit, [osf.io/473wg](https://osf.io/473wg/?view_only=c89faf2295bd4178a0446fab4027c1a5))
- `output/features/` (image features)

Tests that need these files are skipped when they are missing. Do not regenerate or approximate the
frozen inputs.

## Main pipeline

```sh
python scripts/validate_dataset.py       # stimulus hashes, formats, approvals
python analysis/human_target.py          # human target
python analysis/features.py              # image features (GPU)
python analysis/baselines.py             # training-free baselines
python model/campaign.py --seeds 0-9     # train and check one configuration (GPU)
python model/extend_curves.py            # readout ranges, then --apply; repeat with --population adm
python model/learned_context.py extract  # learned gates (GPU), then build and crossfit
python model/fit_gate.py                 # gate fit on training identities
python model/gate2.py predictions        # pre-evaluation checks
python analysis/report_figures.py --result docs/evaluation/result.json --out docs/evaluation
```

The held-out evaluation (`model/run_evaluation.py`) was run and scored once; its result is
[docs/evaluation/result.json](docs/evaluation/result.json). It refuses to show a network its held-out
identity unless every file recorded in `config/freeze.json` is unchanged. The folder READMEs list the remaining scripts and options.

## Reference

M. Matamala-Gomez, F. Frisco, G. Guidali, C. Lega, A. Beacco, N. Bolognini and A. Maravita, "Virtual body
continuity during action observation affects motor cortical excitability," *Scientific Reports* 15, 13364
(2025). [doi:10.1038/s41598-025-97695-9](https://doi.org/10.1038/s41598-025-97695-9)

The image generation models keep their own licenses:
[RealVisXL V4.0](https://huggingface.co/SG161222/RealVisXL_V4.0),
[Xinsir ControlNet Canny SDXL](https://huggingface.co/xinsir/controlnet-canny-sdxl-1.0),
[SDXL VAE fp16 fix](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix).
