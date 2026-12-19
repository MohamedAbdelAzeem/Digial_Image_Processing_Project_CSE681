from pathlib import Path
import numpy as np
from PIL import Image
from data.paths import KODAK_DIR
from . import config

def evaluation_images(directory):
    return sorted(path for path in directory.iterdir() if path.is_file() and
                  path.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'})

def load_dataset(WORK):
    if config.IMAGE_MODE == 'smoke':
        images_dir = Path(config.RESULTS_ROOT) / 'smoke_images'
        images_dir.mkdir(parents=True, exist_ok=True)
        y, x = np.mgrid[0:256, 0:256]
        for i in range(2):
            arr = np.stack([x, y, (x+y+i*60)%256], axis=-1).astype(np.uint8)
            Image.fromarray(arr).save(images_dir / f'smoke_{i}.png')
    elif config.IMAGE_MODE == 'kodak':
        images_dir = KODAK_DIR
    elif config.IMAGE_MODE == 'custom':
        images_dir = WORK / 'data' / 'custom'
    elif config.IMAGE_MODE == 'folder':
        images_dir = Path(config.IMAGE_FOLDER)
    else:
        raise ValueError('Unknown IMAGE_MODE')
    if not images_dir.is_dir():
        raise FileNotFoundError(f'Dataset folder missing: {images_dir}. Prepare data first.')
    images = evaluation_images(images_dir)
    assert images, f'No images in {images_dir}'
    if config.IMAGE_MODE == 'kodak':
        expected = {f'kodim{i:02d}.png' for i in range(1, 25)}
        assert {p.name for p in images} == expected, 'Kodak must contain exactly its 24 PNG images'
    if config.MAX_IMAGES is not None:
        assert isinstance(config.MAX_IMAGES, int) and config.MAX_IMAGES > 0
        images = images[:config.MAX_IMAGES]
    print(f'Dataset: {images_dir} | Images: {len(images)}')
    for p in images:
        with Image.open(p) as im:
            assert min(im.size) > 160, f'MS-SSIM requires minimum side >160: {p}'

    return images_dir, images
