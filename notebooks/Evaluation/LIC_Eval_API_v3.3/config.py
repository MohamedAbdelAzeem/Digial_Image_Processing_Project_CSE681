from pathlib import Path

# Standalone workspace next to the API directory; edit if using another location.
WORKSPACE = Path(__file__).resolve().parent.parent / 'workspace'
MODEL_RUN = [1, 2, 3, 4, 5]  # list of IDs, 'ALL', or 'RANDOM'
ENABLE_LEARNED = True
ENABLE_JPEG = True
IMAGE_MODE = 'kodak'  # kodak, custom, folder, smoke
IMAGE_FOLDER = str(WORKSPACE / 'data' / 'custom')
DATASET_NAME = 'my_test_set'
MAX_IMAGES = None
JPEG_QUALITIES = [10, 20, 30, 50, 70, 90]
REPEATS = 3
WARMUP = 1
CPU_THREADS = 2
SAVE_BITSTREAMS = True
SAVE_RECONSTRUCTED = True
RESUME_EVALUATION = True
# Optional persistent output directory on mounted Drive:
RESULTS_ROOT = str(WORKSPACE / 'results_v3')

ENABLE_COMPRESSAI = False  # opt-in: downloads pretrained weights
COMPRESSAI_QUALITIES = [1, 3, 5]
