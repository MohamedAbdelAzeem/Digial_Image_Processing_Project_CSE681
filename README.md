# Digital Image Processing Project — CSE681

Lightweight Learned Image Compression for Laptop-Class Training.

## Create the project environment

All project dependencies are defined in `environment.yml`.

Install [Miniforge](https://github.com/conda-forge/miniforge) or another Conda
distribution, then open Anaconda Prompt or PowerShell in this repository and run:

```powershell
conda env create -f environment.yml
conda activate dip-project1
```

If you already created this environment using an older version of the YAML file,
update it to match the current dependencies:

```powershell
conda env update -n dip-project1 -f environment.yml --prune
conda activate dip-project1
```

## Download the datasets

From the repository root with `dip-project1` active, run the downloader as a module
from `src` so Python can resolve its `data` package:

```powershell
cd src
python -m data.download_data --data-root "D:/datasets/dip"
```

The default data root is the repository's `data` folder. It must contain separate
`DIV2K_train_HR` and `DIV2K_valid_HR` folders. Kodak and Tecnick are reserved for
final evaluation.

## Train with different configurations

From the repository root, activate the existing environment and start a bounded
GPU smoke run:

```powershell
conda activate dip-project1
python -m scripts.train --config configs/smoke_test.yaml
```

Run configuration are specified using YAML files in the `configs` folder, such as `configs/smoke_test.yaml` for quick tests and `configs/experiments/narrow.yaml` for narrower models.

### Command options

Use exactly one of `--config` for a new run or `--resume` for an existing run.

| Option | Purpose |
| --- | --- |
| `--config PATH` | Start a new run using a YAML configuration. |
| `--resume PATH` | Continue from the latest checkpoint in a run folder. |
| `--set KEY=VALUE` | Override a setting; repeat for multiple overrides. |
| `--data-root PATH` | Use a different folder containing the two DIV2K splits; otherwise use `DIP_DATA_ROOT` or the repository's `data` folder. |
| `--runs-root PATH` | Store new runs elsewhere; otherwise use `DIP_RUNS_ROOT` or the repository's `runs` folder. |
| `--log-interval N` | Log training metrics every N steps; default 10. |

See all options with `python -m scripts.train --help`.

### Configuration precedence

Each new run merges settings in this order; later values replace earlier ones:

```text
configs/base.yaml          shared defaults
-> selected YAML           overrides, e.g. configs/smoke_test.yaml
-> --set                   command-line overrides
```

For standalone runs, `base.yaml` supplies the default widths (`num_channels: 32`,
`latent_channels: 48`), lambda, learning rates, crop size, seed, batch size,
five-epoch budget, `num_workers: 4` and `device: cuda`. A parameter-variant YAML
only overrides the parameter being tested. The smoke file overrides the budget
to 20 steps and uses `num_workers: 0` to avoid worker startup overhead.
This command additionally changes the model width to 24 for a new run:

```powershell
python -m scripts.train --config configs/smoke_test.yaml --set num_channels=24
```

For reusable variants, create a YAML file such as `configs/experiments/narrow.yaml`:

```yaml
num_channels: 24
device: cuda (or cpu    )
max_steps: 20 
max_epochs: null (# no limit)
```

```powershell
python -m scripts.train --config configs/experiments/narrow.yaml --set batch_size=4
```

Each command starts a separate run. Keep data, seed, lambda and budget fixed when
comparing widths. Write scientific notation with a decimal point, such as
`1.0e-4`. When both step and epoch limits are set, the first reached stops the run.

### Run files

The command prints the run folder, normally `runs/<config>-<timestamp>/`:

```text
<run-folder>/
├── config.yaml             resolved settings
├── provenance.json         code, software and data fingerprints
├── logs/train.log          training and validation log
├── checkpoints/latest.pt   latest saved state; use this to resume
├── checkpoints/best.pt     lowest validation-loss model; use this for evaluation
└── summary.json            metrics, timing, memory and codec check
```

### Compare runs

Plot all completed runs under `runs/` from the repository root:

```powershell
python -m scripts.plot_runs
```

To select specific run folders, pass their paths instead:

```powershell
python -m scripts.plot_runs "runs/<first-run>" "runs/<second-run>" --output "results/comparison.png"
```

For runs stored elsewhere, use `--runs-root "D:/dip-runs"` or set `DIP_RUNS_ROOT`.
The default image is `results/training_metrics.png`; choose another `--output`
or add `--overwrite` to replace it. The plot shows training and validation
rate-distortion loss, estimated BPP and MSE, plus training auxiliary loss.
Estimated BPP is not actual coded BPP. The command prints settings and final
steps for comparison; check data fingerprints and training budgets separately.
Step-limited runs can include a partial epoch. Folders without a valid
`summary.json`, including unfinished runs, are skipped during discovery; an
explicitly selected invalid folder produces an error.

### Rerun from scratch

Pass a previous run's resolved configuration to `--config`. This creates a new
run and initializes a new model; it does not load the old checkpoint:

```powershell
python -m scripts.train --config "runs/<run-folder>/config.yaml"
```

Replace `<run-folder>` with the actual folder name, or use its full path. Use the
same data and software environment for comparison; GPU results may differ.

### Resume an interrupted run

Use the existing run folder and its `checkpoints/latest.pt`:

```powershell
python -m scripts.train --resume "runs/<run-folder>"
```

To extend a completed 20-step smoke run to 40 total steps, use:

```powershell
python -m scripts.train --resume "runs/<run-folder>" --set max_steps=40
```

Use the same data split and environment. Only `max_steps`, `max_epochs`,
`num_workers` and `device` may change on resume; limits count from the start of
the run. Checkpoints advance only after healthy validation. An interruption
replays work after the last healthy checkpoint; if none exists, the interrupted
run cannot be resumed with `scripts.train`. A run with `failure.json` is terminal.

## Evaluate checkpoints

With `dip-project1` active, evaluate a checkpoint and JPEG on the DIV2K validation
set from the repository root:

```powershell
python -m scripts.evaluate --image-dir data/DIV2K_valid_HR --checkpoint "runs/<run-folder>/checkpoints/best.pt" --jpeg-quality 10 20 30 50 70 --plot
```

Replace `<run-folder>` with your run folder. Repeat `--checkpoint` to compare
multiple models, or omit it for JPEG only. For a quick synthetic JPEG check, use
`python -m scripts.evaluate --image-mode smoke --jpeg-quality 50 --repeats 1 --warmup 0`.
See `python -m scripts.evaluate --help` for image modes and other options. Only use
Kodak or Tecnick for final evaluation, not training or model selection.

Results are written under `results/evaluation/<dataset>/<experiment-id>/`, with a
manifest, per-codec `per_image_results.csv` and `summary.csv`, and, by default,
bitstreams and reconstructed images. `--plot` also generates PSNR/BPP and
MS-SSIM/BPP plots. The evaluator measures actual JPEG or complete SH01 bytes,
8-bit RGB PSNR, MS-SSIM, and CPU encoding/decoding times. Identical runs resume
completed images; changes to source, inputs, checkpoints or settings produce a
different experiment ID. The optional CompressAI reference counts entropy strings
only, not complete serialized files. The plotter connects all learned checkpoints,
so do not interpret mixed architectures as a single rate-distortion curve. This
evaluation command does not compute BD-rate. The integrated environment uses the
versions in `environment.yml`, not necessarily the standalone notebook's original
pinned versions.

## Tune compact models with Optuna

The goal is to find models with fewer channels than the `(N=128, M=192)`
CompressAI reference and compare their rate-distortion performance with JPEG.
Before a full grid run, verify the data root contains the 800 DIV2K training
and 100 validation images in their separate folders. From the repository root
with `dip-project1` active, run the short training and resume checks manually:

```bash
python -m pytest -q tests/test_tuning.py::test_screen_interrupt_resumes_from_saved_epoch tests/test_tuning.py::test_screen_runs_and_reopens_without_repeating_trials tests/test_tuning.py::test_tuning_cli_all_on_synthetic_images
```

After those pass, run both phases with:

```powershell
python -m scripts.tune --device cpu
```

This command starts real training. The defaults are study `compact-grid32-v1`
and output root `results/tuning-grid32`, separate from the historical studies. DIV2K
training images are used for gradient updates and DIV2K validation images for model
selection. Kodak and Tecnick are reserved for final evaluation; earlier Kodak
results have already been inspected.

### Phase 1: Screen model configurations

**What it does:** Optuna scores healthy runs that finish the full screening budget
by the median DIV2K validation rate-distortion loss over their final three epochs
(epochs 48 to 50 by default). A one- or two-epoch screen uses all its epochs.
The two lowest-scoring distinct `(N, M)` pairs advance to Phase 2. Ties prefer
fewer parameters, then lower trial number. Failed runs do not qualify.

**How:** Optuna queues all 15 combinations of `N = {32, 64, 96}` and
`M = {32, 64, 96, 128, 160}`, including `(64, 96)` once. Each trial starts from
scratch and has a 50-epoch budget at lambda `0.0067`. The main and auxiliary
learning rates are fixed at `0.0001` and `0.001`, with gradient clipping off.
Validation loss uses estimated bitrate and MSE; it is a screening measure, not
proof that a model beats JPEG.

**Outputs:** `<output-root>/studies.sqlite3` stores the study, trial parameters,
epoch metrics, checkpoint paths and parameter counts. Each trial has a separate
run under `<output-root>/<study>/runs/`, containing configuration,
provenance, logs, `checkpoints/latest.pt`, `checkpoints/best.pt` and a summary.
The command reports the median score, final loss, and best loss and epoch
separately. The score ranks the run; `latest.pt` is used for continuation and
`best.pt` still holds the lowest-loss weights for evaluation.

### Phase 2: Compare finalists against JPEG

**What it does:** Each finalist produces a learned rate-distortion curve, which
is compared with a JPEG curve on the same DIV2K validation images. The command
reports the best validation candidate and its PSNR BD-rate relative to JPEG.

**How:** For each finalist, six separately trained models use lambda values
`0.0035`, `0.0067`, `0.013`, `0.025`, `0.0483` and `0.0932`. The 0.0067 model
continues a copy of its Phase 1 checkpoint; the other models start from scratch.
Both use the same frozen study recipe except for lambda and epoch budget.
Each is trained to 150 total epochs. The evaluator measures actual compressed
bytes and RGB PSNR against JPEG qualities `10`, `20`, `30`, `50`, `70` and `90`.
The comparison verifies the requested checkpoint and image hashes, then checks
complete per-image rows, original dimensions and BPP against serialized byte
counts. It uses the arithmetic mean BPP and 8-bit RGB PSNR over the same images
for every point. It does not use aggregate CSVs as the source for BD-rate.

BD-rate uses PCHIP interpolation of log BPP over the common PSNR interval,
without extrapolation. Each curve needs at least four non-dominated points and
all curves must share at least 1 dB; otherwise the result is inconclusive. A
negative validation BD-rate indicates fewer bits than JPEG on that interval,
not a guarantee on Kodak. Six points per curve do not guarantee sufficient
quality overlap.

**Outputs:** `<output-root>/<study>/curves/` contains the finalist
selection, individual runs and checkpoints, `curves.json`, evaluation manifests
and per-image CSVs, and `bd_rate.json` with the curves and comparison result.
The report records the epoch budget. During a new or interrupted curve run, an
older report is marked `stale` until the new comparison finishes.
Individual bitstreams and reconstructions are not saved during tuning; use
`scripts.evaluate` separately to save them. Default timing uses one repeat and
no warmup, so use more repeats for latency reporting.

### Resume and extend

If the command is interrupted, run the **same command** again. It automatically
continues the interrupted trial or model from its last healthy checkpoint and
then runs the remaining work. If interrupted before its first checkpoint, that
model restarts from scratch. The previous incomplete files are retained. The
command also resumes completed evaluation images when their manifest matches.

A nonfinite loss or gradient stops the affected run. A validation loss more
than 100 times the best prior positive validation loss in the same run also
stops it immediately, without replacing either checkpoint. A numerical failure
is recorded in `failure.json` and is not retried. Other trials or lambda runs
continue. If any scheduled finalist point is missing, `bd_rate.json` reports
`inconclusive` without a winner.

Only one process on the same machine can run a study in the same output folder
at a time. If an earlier evaluation process is still finishing, the restarted
command waits for it. Non-numerical errors stop the sweep, leaving the same
trial available to resume after the issue is fixed. Phase 2 starts only when
all 15 pairs have completed or failed numerically and at least two eligible
finalists remain. CPU resume is bitwise exact only with `--workers 0`.

To continue finalist models from 150 to 250 **total** epochs, run:

```powershell
python -m scripts.tune --device cpu --curve-epochs 250
```

Keep the same study, data, device and screening settings when resuming. Data
fingerprints check file names and sizes, not image contents, so do not modify
the dataset during a study. Changes to settings, relevant source or software
versions require a new `--study` name. `--data-root`, `--output-root`,
`--lambdas` and `--jpeg-quality` select data, storage and comparison points;
custom lambdas must include `0.0067` and at least four unique positive values.
See `python -m scripts.tune --help` for all options.

### Final Kodak-24 evaluation

Only a valid negative DIV2K comparison freezes a candidate, using the exact
checkpoint snapshots and JPEG qualities recorded in `bd_rate.json`. Do not
retune on Kodak. Earlier models were already evaluated on Kodak, which should
be disclosed when reporting the new comparison.

From Git Bash in the repository root, with `dip-project1` active, print the
evaluation command for the frozen curve (adjust the Kodak folder as needed):

```bash
div2k_report=results/tuning-grid32/compact-grid32-v1/curves/bd_rate.json
python -m scripts.report_rd --div2k-report "$div2k_report" --image-dir data/Kodak
```

The command above does not encode images. You or the evaluation owner runs the
printed `scripts.evaluate` command. Use the directory it prints after
`EVALUATION PASS:` to generate the separate Kodak report:

```bash
python -m scripts.report_rd --div2k-report "$div2k_report" --image-dir data/Kodak --evaluation-dir "<completed Kodak results directory>"
```

The report verifies the exact Kodak-24 file set and frozen evaluation points,
then writes `kodak-bd-rate.json` beside the DIV2K report without changing it.
Report the Kodak result on its own common PSNR interval. A nonnegative result
does not beat JPEG; an invalid comparison remains inconclusive.

## Render the report template

Following the course guide, install [TeX Live](https://www.tug.org/texlive/)
separately from Conda. Include the LaTeX packages used by the template, such as
`geometry`, `natbib`, `booktabs`, and `hyperref`. Open a new terminal after
installation and confirm that the tools are available:

```powershell
pdflatex --version
bibtex --version
```

Edit `report.tex` and `references.bib`, then run the following commands from the
repository folder, proceeding only if each command succeeds:

```powershell
pdflatex report.tex
bibtex report
pdflatex report.tex
pdflatex report.tex
```

This creates `report.pdf` in the repository. BibTeX generates the bibliography;
the additional LaTeX runs resolve citations and cross-references. Keep one shared
`references.bib` for all three milestones. Conda activation is not required to
render the report.

Alternatively, upload `report.tex` and `references.bib` to
[Overleaf](https://www.overleaf.com/) and click **Recompile**.

## Project code dependencies

C++ build toolchain on Windows; see the
[CompressAI installation instructions](https://interdigitalinc.github.io/CompressAI/installation.html).
