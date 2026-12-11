# LIC Evaluation API v3.3 (Student C)

Standalone source extracted from `../LIC_Colab_Refactored_v3.3.ipynb` at commit `ab62e1c3424ebfda7cbd09dcff4b674280ebfd81`. The archive contains the same files as this directory. All 14 Python modules come from the notebook's writefile cells; only the two Colab-specific default paths in config.py have been adapted for a local workspace. This is not the earlier v0.1 API. No model weights, datasets or raw benchmark results are bundled.

## Setup

Use Python 3.12 and Git. Run these commands from this API directory in Bash (Linux/macOS/WSL). On Windows, activate the virtual environment with `..\workspace\.venv\Scripts\Activate.ps1` instead; the remaining Python and Git commands can be run in PowerShell, creating the workspace directory with `New-Item -ItemType Directory -Force ../workspace`.

```bash
mkdir -p ../workspace
python3.12 -m venv ../workspace/.venv
source ../workspace/.venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0
python -m pip install -r requirements.txt
python -m pip check
git clone https://github.com/MohamedAbdelAzeem/Digial_Image_Processing_Project_CSE681.git ../workspace/student_b
git -C ../workspace/student_b checkout --detach 49eefd94a109cb8c9592cc2ed6747ff486a50ba1
```

The pinned Student B checkout must contain src/codec/inference.py and the trained runs/*/checkpoints/best.pt files. Even for a JPEG-only CLI benchmark, the original runner records the Student B Git revision in its manifest. Keep the virtual environment outside the API source directory, since the runner hashes all .py files under the API directory.

## Regression and evaluation

Run the included JPEG round-trip/resume regression:

```bash
python test_v3.py
```

For a small smoke run, edit config.py: set IMAGE_MODE = 'smoke', ENABLE_LEARNED = False, JPEG_QUALITIES = [50], REPEATS = 1 and WARMUP = 0. For the original Kodak comparison, restore the supplied configuration and download the 24 images:

```bash
python -c "from pathlib import Path; from urllib.request import urlretrieve; d=Path('../workspace/data/kodak'); d.mkdir(parents=True, exist_ok=True); [urlretrieve('https://r0k.us/graphics/kodak/kodak/'+n,d/n) for n in [f'kodim{i:02d}.png' for i in range(1,25)] if not (d/n).exists()]"
python -u run_evaluation.py "$(python -c 'from pathlib import Path; print(Path("../workspace").resolve())')"
```

The same run command works for smoke mode without downloading Kodak. In PowerShell, pass the absolute workspace path with `python -u run_evaluation.py (Resolve-Path ../workspace).Path`. For custom local images, place them in ../workspace/data/custom and use IMAGE_MODE = 'custom', or choose 'folder' and set IMAGE_FOLDER. If using a different workspace, update WORKSPACE in config.py to match the runner argument.

Results are written beneath ../workspace/results_v3. The runner prints the exact experiment directory, also stored in ../workspace/last_results_v3.txt. Generate plots from completed per-image CSVs:

```bash
python lic_eval/plots.py "$(cat ../workspace/last_results_v3.txt)"
```

PowerShell: `python lic_eval/plots.py (Get-Content ../workspace/last_results_v3.txt -Raw)`. Optional visualization ZIP: `python -m zipfile -c visualization.zip <experiment-directory>/visualization_v3` (replace the placeholder).

## Source layout

- lic_eval/evaluator.py: per-image encode/decode, timing, persistence and resume.
- lic_eval/metrics.py: BPP, PSNR and MS-SSIM.
- lic_eval/adapters/: JPEG, Student B and optional CompressAI interfaces.
- config.py, dataset_loader.py, model_registry.py, run_evaluation.py: standalone benchmark entry point.
- lic_eval/plots.py: independent rate-distortion plotting.
- test_v3.py: JPEG regression.

For direct Python imports, run from this directory or add it to PYTHONPATH. See the original notebook for interactive Colab dataset upload and reconstruction comparison. The historical aggregate CSV remains in the repository's benchmark directory. The extraction does not regenerate the original raw benchmark outputs; full runtime validation remains to be performed.
