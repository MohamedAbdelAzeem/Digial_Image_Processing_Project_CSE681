# Student C Evaluation API

The extracted v3.3 evaluation scripts now live in `src/evaluation/`, with the
command-line entry point in `scripts/evaluate.py` and tests in
`tests/test_evaluation.py`. The shared `environment.yml` defines their dependencies.
See the repository README for setup, commands and output. The original Colab
notebook and ZIP remain as historical standalone artifacts; their separate
environment and workspace instructions do not apply to the integrated CLI.

The historical Kodak aggregate CSV was reconstructed from reported values; the
original per-image outputs and manifest were not recovered.
