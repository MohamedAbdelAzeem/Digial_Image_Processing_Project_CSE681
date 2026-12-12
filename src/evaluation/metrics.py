import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio


def calculate_bpp(size_bytes: int, width: int, height: int) -> float:
    if size_bytes < 0 or width <= 0 or height <= 0:
        raise ValueError("size_bytes must be >= 0 and dimensions must be > 0")
    return 8.0 * size_bytes / (width * height)


def _rgb_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def calculate_psnr(original: Image.Image, reconstructed: Image.Image) -> float:
    x, y = _rgb_array(original), _rgb_array(reconstructed)
    if x.shape != y.shape:
        raise ValueError(f"Image shape mismatch: {x.shape} != {y.shape}")
    return float(peak_signal_noise_ratio(x, y, data_range=255))


def calculate_ms_ssim(original: Image.Image, reconstructed: Image.Image) -> float:
    try:
        import torch
        from pytorch_msssim import ms_ssim
    except ImportError as exc:
        raise ImportError(
            "MS-SSIM requires PyTorch and pytorch-msssim. "
            "Update the dip-project1 environment from environment.yml."
        ) from exc

    x = np.array(_rgb_array(original), copy=True)
    y = np.array(_rgb_array(reconstructed), copy=True)

    if x.shape != y.shape:
        raise ValueError(f"Image shape mismatch: {x.shape} != {y.shape}")

    tx = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    ty = torch.from_numpy(y).permute(2, 0, 1).unsqueeze(0).float() / 255.0

    with torch.no_grad():
        return float(ms_ssim(tx, ty, data_range=1.0, size_average=True).item())
