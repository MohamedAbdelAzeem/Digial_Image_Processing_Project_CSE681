"""Print the frozen Kodak evaluation command or report BD-rate from existing results."""

import argparse
import json
import math
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluation.bd_rate import compare_curves
from evaluation.rd_results import KODAK_NAMES, RD_METRICS, file_sha256, image_inputs, read_rd_results
from training.checkpoint import write_text_atomic


def _read_handoff(path: Path) -> tuple[dict, dict]:
    validation = json.loads(path.read_text(encoding="utf-8"))
    if (validation.get("dataset") != "div2k-validation" or validation.get("status") != "complete"
            or validation.get("metrics") != RD_METRICS or validation.get("beats_jpeg") is not True
            or "kodak_handoff" not in validation):
        raise ValueError("A completed, negative DIV2K comparison with a frozen Kodak handoff is required")
    handoff = validation["kodak_handoff"]
    candidate = handoff["candidate"]
    rate = validation["comparison"]["candidates"][candidate]["bd_rate_percent"]
    if candidate != validation["best_candidate"] or not math.isfinite(rate) or rate >= 0:
        raise ValueError("Frozen candidate does not match the qualifying DIV2K result")
    points = handoff["checkpoints"]
    lambdas = [point["lmbda"] for point in points]
    if len(set(lambdas)) < 4 or len(lambdas) != len(set(lambdas)) or lambdas != validation["curve_lambdas"][candidate]:
        raise ValueError("Frozen checkpoints do not cover the selected DIV2K curve")
    names = set()
    for point in points:
        snapshot = Path(point["path"])
        if snapshot.stem != point["name"] or point["name"] in names or file_sha256(snapshot) != point["sha256"]:
            raise ValueError(f"Frozen checkpoint identity does not match: {snapshot}")
        names.add(point["name"])
    qualities = validation["jpeg_qualities"]
    if (len(qualities) < 4 or len(set(qualities)) != len(qualities)
            or any(type(quality) is not int or not 1 <= quality <= 95 for quality in qualities)):
        raise ValueError("Invalid frozen JPEG quality settings")
    return validation, handoff


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--div2k-report", type=Path, required=True, help="DIV2K bd_rate.json containing the frozen handoff")
    parser.add_argument("--image-dir", type=Path, required=True, help="Folder with the 24 Kodak PNG images")
    parser.add_argument("--evaluation-dir", type=Path, help="Kodak result directory printed by scripts.evaluate")
    args = parser.parse_args(argv)
    try:
        validation, handoff = _read_handoff(args.div2k_report)
        images, dimensions = image_inputs(args.image_dir)
        if dimensions.keys() != KODAK_NAMES:
            raise ValueError("Kodak-24 must contain exactly kodim01.png through kodim24.png")
        validation_digest = file_sha256(args.div2k_report)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))

    qualities = validation["jpeg_qualities"]
    points = handoff["checkpoints"]
    if args.evaluation_dir is None:
        command = ["python", "-m", "scripts.evaluate", "--image-mode", "folder", "--image-dir",
                   str(args.image_dir.resolve()), "--dataset-name", "kodak-24", "--output-root",
                   str((args.div2k_report.parent / "kodak-evaluation").resolve()), "--no-bitstreams",
                   "--no-reconstructions", "--repeats", "1", "--warmup", "0", "--cpu-threads", "2",
                   "--jpeg-quality", *map(str, qualities)]
        for point in points:
            command.extend(("--checkpoint", point["path"]))
        print(shlex.join(command))
        return 0

    output = args.div2k_report.with_name("kodak-bd-rate.json")
    if output.resolve() == args.div2k_report.resolve():
        parser.error("The Kodak output must not overwrite the DIV2K report")
    candidate = handoff["candidate"]
    directory = args.evaluation_dir.resolve()
    report = {"dataset": "kodak-24", "image_count": len(images), "metrics": RD_METRICS,
              "evaluation_dir": str(directory), "div2k_report_sha256": validation_digest,
              "candidate": candidate, "widths": handoff["widths"], "epochs": handoff["curve_epochs"],
              "jpeg_qualities": qualities, "curve_lambdas": {candidate: [point["lmbda"] for point in points]}}
    try:
        _, measured = read_rd_results(directory, images, dimensions,
                                     {point["name"]: point["sha256"] for point in points}, qualities)
        reference = [measured[f"jpeg-q{quality}"] for quality in qualities]
        curve = [measured[point["name"]] for point in points]
        report.update(jpeg=reference, curves={candidate: curve},
                      evaluation_manifest_sha256=file_sha256(directory / "manifest.json"))
        comparison = compare_curves(reference, {candidate: curve})
        rate = comparison["candidates"][candidate]["bd_rate_percent"]
        report.update(status="complete", comparison=comparison, beats_jpeg=rate < 0)
        lower, upper = comparison["psnr_interval_db"]
        print(f"Kodak-24 BD-rate vs JPEG: {rate:+.2f}% over {lower:.3f} to {upper:.3f} dB")
    except (OSError, ValueError) as error:
        report.update(status="inconclusive", reason=str(error))
        print(f"Kodak-24 BD-rate inconclusive: {error}")
    write_text_atomic(output, json.dumps(report, indent=2))
    print(f"Report: {output.resolve()}")
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())