
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image

from .adapters.base import EncodedImage
from .metrics import (
    calculate_bpp,
    calculate_psnr,
    calculate_ms_ssim,
)


def _validate_encoded(encoded, adapter_name):
    if not isinstance(encoded, EncodedImage):
        raise TypeError(
            f"{adapter_name}.encode() must return EncodedImage"
        )

    if (
        isinstance(encoded.size_bytes, bool)
        or not isinstance(encoded.size_bytes, (int, np.integer))
        or encoded.size_bytes < 0
    ):
        raise ValueError("EncodedImage.size_bytes must be a non-negative integer")

    if not isinstance(encoded.size_definition, str) or not encoded.size_definition.strip():
        raise ValueError("size_definition must be a non-empty string")


def _timed_encode(adapter, image, repeats, warmup):
    # Warm-up: exclude initial execution from timing.
    for _ in range(warmup):
        adapter.synchronize()
        adapter.encode(image)
        adapter.synchronize()

    timings = []
    encoded = None

    for _ in range(repeats):
        adapter.synchronize()
        start = perf_counter()

        encoded = adapter.encode(image)

        adapter.synchronize()
        timings.append((perf_counter() - start) * 1000.0)

    _validate_encoded(encoded, adapter.name)

    return encoded, float(np.median(timings))


def _timed_decode(adapter, encoded, repeats, warmup):
    # Warm-up: exclude initial execution from timing.
    for _ in range(warmup):
        adapter.synchronize()
        adapter.decode(encoded)
        adapter.synchronize()

    timings = []
    reconstructed = None

    for _ in range(repeats):
        adapter.synchronize()
        start = perf_counter()

        reconstructed = adapter.decode(encoded)

        adapter.synchronize()
        timings.append((perf_counter() - start) * 1000.0)

    if not isinstance(reconstructed, Image.Image):
        raise TypeError(
            f"{adapter.name}.decode() must return a PIL Image"
        )

    return reconstructed, float(np.median(timings))


def evaluate_dataset(
    image_paths,
    adapter,
    output_dir="lic_eval_results",
    repeats=10,
    warmup=2,
    resume=True, save_bitstreams=True, save_reconstructed=True,
):
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be an integer >= 1")

    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup must be an integer >= 0")

    if not getattr(adapter, "name", None):
        raise ValueError("Adapter must have a non-empty name")

    paths = [Path(p) for p in image_paths]

    if not paths:
        raise ValueError("No input images were provided")

    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    csv = output / "per_image_results.csv"
    def atomic_csv(frame, path):
        temp = path.with_suffix(".tmp")
        frame.to_csv(temp, index=False)
        temp.replace(path)
    rows = pd.read_csv(csv).to_dict("records") if resume and csv.exists() else []
    if len({p.name for p in paths}) != len(paths):
        raise ValueError('Duplicate input basenames')
    if any(r['codec'] != adapter.name for r in rows):
        raise ValueError('Resume codec mismatch')
    def artifacts_ok(row):
        name = row['image']
        try:
            if save_bitstreams:
                stream = adapter.load_bitstream(output/'bitstreams'/(name+adapter.bitstream_suffix))
                if stream.size_bytes != row['compressed_bytes'] or stream.size_definition != row['size_definition']:
                    return False
            if save_reconstructed:
                with Image.open(output/'reconstructed'/(name+'.png')) as im:
                    im.verify()
            return True
        except (OSError, ValueError, KeyError, TypeError):
            return False
    rows = [r for r in rows if artifacts_ok(r)]
    done = {row["image"] for row in rows}
    if len(done) != len(rows) or not done.issubset({p.name for p in paths}):
        raise ValueError("Invalid resume CSV")
    started = perf_counter()

    for index, path in enumerate(paths, start=1):

        if path.name in done:
            print(f"[{index}/{len(paths)}] {path.name}: already complete", flush=True)
            continue
        with Image.open(path) as source:
            original = source.convert("RGB").copy()

        encoded, encode_ms = _timed_encode(
            adapter, original, repeats, warmup
        )

        reconstructed, decode_ms = _timed_decode(
            adapter, encoded, repeats, warmup
        )

        if reconstructed.size != original.size:
            raise ValueError(
                f"{adapter.name} changed dimensions for {path.name}: "
                f"{original.size} -> {reconstructed.size}"
            )

        width, height = original.size

        row = {
            "codec": adapter.name,
            "image": path.name,
            "width": width,
            "height": height,
            "compressed_bytes": int(encoded.size_bytes),
            "size_definition": encoded.size_definition,
            "bpp": calculate_bpp(
                encoded.size_bytes, width, height
            ),
            "psnr_db": calculate_psnr(
                original, reconstructed
            ),
            "ms_ssim": calculate_ms_ssim(
                original, reconstructed
            ),
            "encode_time_ms": encode_ms,
            "decode_time_ms": decode_ms,
        }

        if save_reconstructed:
            dest = output / "reconstructed"
            dest.mkdir(exist_ok=True)
            target = dest / (path.name + ".png")
            temp = target.with_name(target.name + ".tmp")
            reconstructed.save(temp, format="PNG")
            temp.replace(target)
        if save_bitstreams:
            dest = output / "bitstreams"
            dest.mkdir(exist_ok=True)
            target = dest / (path.name + adapter.bitstream_suffix)
            temp = target.with_name(target.name + '.tmp')
            adapter.save_bitstream(encoded, temp)
            temp.replace(target)
        rows.append(row)
        atomic_csv(pd.DataFrame(rows), csv)

        print(
            f"[{index}/{len(paths)}] {path.name}: "
            f"BPP={row['bpp']:.5f}, "
            f"PSNR={row['psnr_db']:.3f} dB, "
            f"MS-SSIM={row['ms_ssim']:.5f} | elapsed={perf_counter()-started:.1f}s", flush=True
        )

    per_image = pd.DataFrame(rows)

    numeric = [
        "compressed_bytes",
        "bpp",
        "psnr_db",
        "ms_ssim",
        "encode_time_ms",
        "decode_time_ms",
    ]

    summary = (
        per_image
        .groupby(["codec", "size_definition"], as_index=False)[numeric]
        .mean()
        .rename(columns={c: f"avg_{c}" for c in numeric})
    )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    atomic_csv(per_image, csv)

    atomic_csv(summary, output / "summary.csv")

    print(f"\nResults saved to: {output.resolve()}")

    return per_image, summary
