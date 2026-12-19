"""Run compact-model screening and finalist JPEG comparisons."""

import argparse
import math
import sys
from pathlib import Path

from filelock import FileLock, Timeout

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from data.paths import RAW_DATA_ROOT
from training.tuning import (
    SCREEN_GRID, SCREEN_LAMBDA, create_screen_study, run_screen, screen_progress, select_finalists,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPOSITORY / "configs" / "base.yaml")
    parser.add_argument("--data-root", type=Path, default=RAW_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=REPOSITORY / "results" / "tuning-grid32")
    parser.add_argument("--study", default="compact-grid32-v1")
    parser.add_argument("--epochs", type=int, default=50, help="screening epoch budget")
    parser.add_argument("--curve-epochs", type=int, default=150)
    parser.add_argument("--lambdas", type=float, nargs="+", default=None)
    parser.add_argument("--jpeg-quality", type=int, nargs="+", default=None)
    parser.add_argument("--eval-repeats", type=int, default=1)
    parser.add_argument("--eval-warmup", type=int, default=0)
    parser.add_argument("--eval-threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    if not args.study or Path(args.study).name != args.study or args.study in (".", ".."):
        parser.error("study must be a single directory name")
    if args.curve_epochs < 1 or args.eval_repeats < 1 or args.eval_warmup < 0 or args.eval_threads < 1:
        parser.error("epochs, repeats and threads must be positive; warmup cannot be negative")
    if args.curve_epochs < args.epochs:
        parser.error("curve-epochs cannot be less than the screening epoch budget")
    if args.lambdas is not None and (
        len(args.lambdas) < 4 or len(set(args.lambdas)) != len(args.lambdas)
        or SCREEN_LAMBDA not in args.lambdas
        or any(not math.isfinite(value) or value <= 0 for value in args.lambdas)
    ):
        parser.error("lambdas need at least four unique positive values including 0.0067")
    if args.jpeg_quality is not None and (
        len(args.jpeg_quality) < 4 or len(set(args.jpeg_quality)) != len(args.jpeg_quality)
        or any(not 1 <= value <= 95 for value in args.jpeg_quality)
    ):
        parser.error("jpeg-quality needs at least four unique values from 1 to 95")
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(root / f"{args.study}.lock"), timeout=0):
            return run_study(args, root)
    except Timeout:
        parser.exit(2, "Another tuning process is already using this study.\n")


def run_study(args, root: Path) -> int:
    runs_root = root / args.study / "runs"
    train_dir = args.data_root / "DIV2K_train_HR"
    valid_dir = args.data_root / "DIV2K_valid_HR"
    study = create_screen_study(
        config_path=args.config, train_dir=train_dir, valid_dir=valid_dir,
        runs_root=runs_root, storage_path=root / "studies.sqlite3", study_name=args.study,
        epochs=args.epochs, device=args.device, workers=args.workers,
    )
    recipe = study.user_attrs["screen_spec"]["settings"]
    print(f"Screening {len(SCREEN_GRID)} width pairs at lambda={SCREEN_LAMBDA:g}: "
          f"{args.epochs} epochs each, main LR={recipe['learning_rate']:g}, "
          f"aux LR={recipe['aux_learning_rate']:g}, clipping off", flush=True)
    run_screen(study, config_path=args.config)
    complete, failed = screen_progress(study)
    if complete + failed != len(SCREEN_GRID):
        raise ValueError("All screening grid pairs must finish before training finalist curves")
    print(f"Screening finished: {complete} complete, {failed} failed", flush=True)
    for trial in select_finalists(study):
        attrs = trial.user_attrs
        final_loss = attrs["tail_validation"][-1]["val_loss"]
        print(f"trial={trial.number} median_val_loss={trial.value:.6f} final_val_loss={final_loss:.6f} "
              f"best_val_loss={attrs['best_validation_loss']:.6f} best_epoch={attrs['best_epoch']} "
              f"params={trial.params}")
        print(f"  best checkpoint: {attrs['best_checkpoint']}")
    from training.curves import evaluate_curves, train_curves
    curves_root = root / args.study / "curves"
    groups = train_curves(
        study, config_path=args.config, train_dir=train_dir, valid_dir=valid_dir,
        curves_root=curves_root, epochs=args.curve_epochs, lambda_values=args.lambdas,
    )
    result = evaluate_curves(groups, valid_dir=valid_dir, curves_root=curves_root,
                             repeats=args.eval_repeats, warmup=args.eval_warmup,
                             cpu_threads=args.eval_threads, jpeg_qualities=args.jpeg_quality,
                             epoch_budget=args.curve_epochs)
    if result["status"] != "complete":
        print(f"BD-rate inconclusive: {result['reason']}")
        return 2
    for label, metrics in result["comparison"]["candidates"].items():
        print(f"{label}: BD-rate versus JPEG {metrics['bd_rate_percent']:+.2f}%")
    print(f"Common PSNR interval: {result['comparison']['psnr_interval_db']}")
    best = result["best_candidate"]
    print(f"Best validation candidate: {best}")
    if result["comparison"]["candidates"][best]["bd_rate_percent"] >= 0:
        print("Neither candidate beats JPEG on this validation interval.")
    elif "kodak_handoff" in result:
        print(f"Frozen Kodak-24 handoff: {curves_root / 'bd_rate.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())