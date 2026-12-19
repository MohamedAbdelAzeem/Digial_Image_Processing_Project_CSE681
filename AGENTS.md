# Agent Instructions

## Project

This is the CSE681 lightweight learned image-compression project. The current Student B path is training a reduced-width CompressAI ScaleHyperprior from scratch. Use the existing source and tests as the authority; `.github/PROJECT_STRUCTURE.md` is a proposed target layout, not a list of files that already exist.

## Python Environment

- Use the Conda environment named `dip-project1` for all Python work: scripts, tests, notebooks, and dependency checks. Do not use system Python or another environment.
- Treat `environment.yml` as the source of truth. If the environment is missing, run `conda env create -f environment.yml`; if it exists, synchronize it with `conda env update -n dip-project1 -f environment.yml --prune`.
- Activate `dip-project1` before Python commands with `conda activate dip-project1`. Use a Jupyter kernel backed by this environment.
- Keep dependency changes in `environment.yml`, then update this environment from that file. Do not install project dependencies into another Python environment.

## Project Constraints

- Keep DIV2K train and validation roles distinct. Never use Kodak or Tecnick for training or model selection; reserve them for final evaluation.
- Preserve the laptop-class compute scope. Do not start full downloads, long training runs, or large artifact generation unless the user explicitly asks.
- Record the model/configuration, seed, data split, software versions, and metric protocol for experiments. Distinguish estimated training BPP from actual coded bytes, and include all streams needed by the decoder in actual-rate reports.
- Keep personal paths, datasets, checkpoints, and generated outputs out of Git. Do not treat notebook cell outputs or historical report text as verification of current code/results.
- Do not assume proposed scripts/configs exist. Check the current repository before using commands listed in `.github/PROJECT_STRUCTURE.md`.

## Continue the Student B Plan

- Before Student B implementation work, read `.github/STUDENT_B_DEVELOPMENT_PLAN.md` and resume at the earliest stage marked `Not implemented`, unless the user requests another scope.
- After completing a stage, update that plan in the same task before finishing. Mark a stage `Implemented` only after all its stated completion checks pass; include the verification date and exact command/result. If work is partial or a check is blocked, leave its status `Not implemented` and note the partial progress or blocker. Never infer completion from files merely existing.
- Update the plan's next-stage guidance when a stage is completed or the user changes a decision. Do not change unrelated stage statuses.
- Current verified checkpoint (2026-11-11): Stage 1 is implemented in `src/models/hyperprior.py`, `src/training/engine.py`, and `tests/test_integration_hyperprior.py`; the focused test passed with 2 tests. Stages 2-6 remain `Not implemented` in the plan.

## Verification

- Activate `dip-project1` before running tests. The focused Student B smoke check is `python -m pytest tests/test_integration_hyperprior.py -q` from the repository root.
- Run the narrowest relevant test after each change, then broader tests when appropriate. Report the actual command and result. If the environment, import path, or hardware blocks a check, state that rather than claiming success.
- For data download/verification commands, follow the current `README.md` and `src/data/` code; paths and CLI options may change as the repository is reorganized.
