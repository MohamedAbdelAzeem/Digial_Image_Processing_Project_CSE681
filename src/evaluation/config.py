from pathlib import Path
from data.paths import DIV2K_VALID_DIR

WORKSPACE = Path(__file__).resolve().parents[2]
MODEL_RUN = [1, 2, 3, 4, 5]  # list of IDs, 'ALL', or 'RANDOM'
ENABLE_LEARNED = False
ENABLE_JPEG = True
IMAGE_MODE = 'folder'  # kodak, custom, folder, smoke
IMAGE_FOLDER = str(DIV2K_VALID_DIR)
DATASET_NAME = 'div2k-validation'
MAX_IMAGES = None
JPEG_QUALITIES = [10, 20, 30, 50, 70, 90]
REPEATS = 3
WARMUP = 1
CPU_THREADS = 2
SAVE_BITSTREAMS = True
SAVE_RECONSTRUCTED = True
RESUME_EVALUATION = True
RESULTS_ROOT = str(WORKSPACE / 'results' / 'evaluation')

ENABLE_COMPRESSAI = False  # opt-in: downloads pretrained weights
COMPRESSAI_QUALITIES = [1, 3, 5]
