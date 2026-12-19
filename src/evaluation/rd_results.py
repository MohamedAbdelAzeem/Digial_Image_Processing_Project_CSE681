"""Read rate-distortion points from verified per-image evaluation results."""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

from PIL import Image

from evaluation.adapters.jpeg import JPEGAdapter
from evaluation.adapters.student_b import StudentBAdapter
from evaluation.dataset_loader import evaluation_images

KODAK_NAMES = {f"kodim{index:02d}.png" for index in range(1, 25)}
RD_METRICS = "Arithmetic mean per-image BPP (complete streams) and 8-bit RGB PSNR"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_inputs(directory: Path) -> tuple[list[dict[str, str]], dict[str, tuple[int, int]]]:
    """Independently identify every source image, without decoding it to a tensor."""
    images = []
    dimensions = {}
    for path in evaluation_images(directory):
        with Image.open(path) as image:
            dimensions[path.name] = image.size
        images.append({"name": path.name, "sha256": file_sha256(path)})
    if not images:
        raise ValueError(f"No evaluation images in {directory}")
    return images, dimensions


def read_rd_point(directory: Path, experiment: str, dimensions: dict[str, tuple[int, int]],
                  *, jpeg: bool) -> tuple[float, float]:
    """Return mean BPP and PSNR only when every expected image has a valid row."""
    definition = JPEGAdapter.size_definition if jpeg else StudentBAdapter.size_definition
    rows = {}
    try:
        with (directory / experiment / "per_image_results.csv").open(encoding="utf-8", newline="") as source:
            for record in csv.DictReader(source):
                name = record["image"]
                if name not in dimensions or name in rows:
                    raise ValueError(f"Unexpected or duplicate image: {name}")
                width, height = int(record["width"]), int(record["height"])
                if (width, height) != dimensions[name]:
                    raise ValueError(f"Image dimensions do not match: {name}")
                if record["codec"] != experiment or record["size_definition"] != definition:
                    raise ValueError(f"Incorrect codec or complete-stream size definition: {name}")
                byte_count = int(record["compressed_bytes"])
                bpp, psnr = float(record["bpp"]), float(record["psnr_db"])
                if byte_count <= 0 or not math.isclose(bpp, 8 * byte_count / (width * height), rel_tol=1e-9):
                    raise ValueError(f"Invalid byte count or inconsistent BPP: {name}")
                if not math.isfinite(psnr):
                    raise ValueError(f"Nonfinite PSNR: {name}")
                rows[name] = (bpp, psnr)
    except (OSError, KeyError, TypeError, ValueError, OverflowError, csv.Error) as error:
        raise ValueError(f"{experiment}: {error}") from error
    if not rows or rows.keys() != dimensions.keys():
        raise ValueError(f"{experiment}: incomplete image coverage")
    return fmean(point[0] for point in rows.values()), fmean(point[1] for point in rows.values())


def read_rd_results(directory: Path, images: list[dict[str, str]], dimensions: dict[str, tuple[int, int]],
                    checkpoints: dict[str, str], jpeg_qualities: list[int]) -> tuple[dict, dict[str, tuple[float, float]]]:
    """Bind results to the requested image hashes, checkpoint hashes and JPEG qualities."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("images") != images:
        raise ValueError("Evaluation manifest image set or content does not match the requested dataset")
    expected = [{"name": name, "sha256": digest} for name, digest in checkpoints.items()]
    actual = manifest.get("checkpoints")
    if (not isinstance(actual, list) or len(actual) != len(expected)
            or not all(point in actual for point in expected)):
        raise ValueError("Evaluation manifest checkpoints do not match the requested snapshots")
    if manifest.get("jpeg_qualities") != jpeg_qualities or manifest.get("compressai_qualities"):
        raise ValueError("Evaluation manifest JPEG qualities or codec set do not match the request")
    points = {name: read_rd_point(directory, name, dimensions, jpeg=False) for name in checkpoints}
    for quality in jpeg_qualities:
        name = f"jpeg-q{quality}"
        points[name] = read_rd_point(directory, name, dimensions, jpeg=True)
    return manifest, points