"""Evaluate selected ScaleHyperprior checkpoints on Kodak and plot mean rate-distortion."""

import argparse
import csv
import os
import sys
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from codec.inference import decode_image, encode_image, image_metrics, load_codec  # noqa: E402
from data.dataset import IMAGE_EXTENSIONS  # noqa: E402
from data.paths import KODAK_DIR  # noqa: E402


def collect_kodak_images(image_dir: Path) -> list[Path]:
    """Return the complete 24-image Kodak set, failing on incomplete or extra data."""
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Kodak image directory does not exist: {image_dir}")
    paths = sorted(
        path
        for path in image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if len(paths) != 24:
        raise ValueError(f"Expected exactly 24 Kodak images in {image_dir}, found {len(paths)}")
    return paths


def resolve_run_path(run: Path, runs_root: Path) -> Path:
    """Resolve an explicit run folder or a run name under the configured runs root."""
    if run.is_dir():
        return run.resolve()
    candidate = runs_root / run
    if candidate.is_dir():
        return candidate.resolve()
    raise FileNotFoundError(f"Run folder not found: {run} (also checked {candidate})")


def evaluate_checkpoint(run_dir: Path, checkpoint_name: str, image_paths: list[Path]) -> dict:
    """Return mean actual coded BPP and per-image RGB PSNR for one checkpoint."""
    checkpoint_path = run_dir / "checkpoints" / checkpoint_name
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model, settings = load_codec(checkpoint_path)
    results = []
    from PIL import Image

    for image_path in image_paths:
        with Image.open(image_path) as source:
            original = source.convert("RGB")
        bitstream = encode_image(model, original)
        reconstruction = decode_image(model, bitstream)
        results.append(image_metrics(original, reconstruction, bitstream))

    return {
        "run": run_dir.name,
        "checkpoint": checkpoint_name,
        "lmbda": settings.lmbda,
        "num_channels": settings.num_channels,
        "latent_channels": settings.latent_channels,
        "image_count": len(results),
        "mean_bpp": mean(result["bpp"] for result in results),
        "mean_psnr_db": mean(result["psnr_db"] for result in results),
    }


def create_plot(results: list[dict]) -> plt.Figure:
    """Plot selected checkpoints as a rate-distortion curve, ordered by measured BPP."""
    points = sorted(results, key=lambda result: result["mean_bpp"])
    figure, axis = plt.subplots(figsize=(8, 6))
    axis.plot(
        [point["mean_bpp"] for point in points],
        [point["mean_psnr_db"] for point in points],
        marker="o",
        label="ScaleHyperprior checkpoints",
    )
    for point in points:
        axis.annotate(
            f"lambda={point['lmbda']:g}",
            (point["mean_bpp"], point["mean_psnr_db"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize="small",
        )
    axis.set_title("ScaleHyperprior rate-distortion on Kodak (24-image mean)")
    axis.set_xlabel("Actual coded bits per pixel (bpp)")
    axis.set_ylabel("Mean RGB PSNR (dB)")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    return figure


def write_summary_csv(path: Path, results: list[dict]) -> None:
    fields = (
        "run", "checkpoint", "lmbda", "num_channels", "latent_channels",
        "image_count", "mean_bpp", "mean_psnr_db",
    )
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs",
        nargs="+",
        type=Path,
        help="explicit run folder paths or run names under --runs-root",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path(os.environ.get("DIP_RUNS_ROOT", REPOSITORY / "runs")),
        help="folder containing run folders (default: DIP_RUNS_ROOT or <repository>/runs)",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=KODAK_DIR,
        help="directory containing exactly 24 Kodak images (default: configured Kodak folder)",
    )
    parser.add_argument(
        "--checkpoint",
        default="best.pt",
        help="checkpoint filename in each run (default: best.pt; use latest.pt if needed)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY / "results" / "kodak_rd.png",
        help="output plot path (default: <repository>/results/kodak_rd.png)",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="summary CSV path (default: same as --output with a .csv extension)",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace existing output files")
    args = parser.parse_args()
    csv_path = args.csv if args.csv is not None else args.output.with_suffix(".csv")

    if not args.overwrite:
        existing = [path for path in (args.output, csv_path) if path.exists()]
        if existing:
            parser.error(f"output already exists: {', '.join(map(str, existing))}; use --overwrite")

    try:
        image_paths = collect_kodak_images(args.image_dir)
        run_dirs = [resolve_run_path(run, args.runs_root) for run in args.runs]
        results = [
            evaluate_checkpoint(run_dir, args.checkpoint, image_paths)
            for run_dir in run_dirs
        ]
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    figure = create_plot(results)
    figure.savefig(args.output, dpi=160)
    plt.close(figure)
    write_summary_csv(csv_path, results)

    for result in results:
        print(
            f"{result['run']} ({args.checkpoint}, lambda={result['lmbda']:g}): "
            f"{result['mean_bpp']:.4f} bpp, {result['mean_psnr_db']:.2f} dB "
            f"over {result['image_count']} images"
        )
    print(f"Saved plot: {args.output}")
    print(f"Saved summary: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())