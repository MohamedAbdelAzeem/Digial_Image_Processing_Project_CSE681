"""Train finalist rate-distortion curves and compare them with JPEG."""

import json
import math
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from evaluation.bd_rate import compare_curves
from evaluation.rd_results import RD_METRICS, file_sha256, image_inputs, read_rd_results
from settings import ExperimentSettings
from training.checkpoint import check_resume_checkpoint, data_fingerprint, load_checkpoint, write_text_atomic
from training.run import find_run_failure, run_experiment
from training.stability import NumericalFailure
from training.tuning import (
    REPOSITORY, SCREEN_LAMBDA, compatible_screen_spec, grid_run_settings, select_finalists,
)

LAMBDAS = (0.0035, 0.0067, 0.013, 0.025, 0.0483, 0.0932)
JPEG_QUALITIES = (10, 20, 30, 50, 70, 90)


def _write_json(path: Path, data: dict) -> None:
    write_text_atomic(path, json.dumps(data, indent=2))


def _train_curve_point(trial, lmbda, *, root, spec, config_path, train_dir, valid_dir, epochs):
    failure = find_run_failure(root)
    if failure is not None:
        raise failure
    checkpoints = [path for path in root.rglob("checkpoints/latest.pt")
                   if not any(part.startswith(".copy-") for part in path.relative_to(root).parts)]
    if len(checkpoints) > 1:
        raise ValueError(f"Multiple checkpoints found in {root}")
    settings = grid_run_settings(spec, trial.params, lmbda=lmbda, epochs=epochs)
    if not checkpoints and lmbda == SCREEN_LAMBDA:
        original = Path(trial.user_attrs["run_dir"])
        checkpoint = load_checkpoint(original / "checkpoints" / "latest.pt")
        if checkpoint["epoch"] != spec["settings"]["max_epochs"]:
            raise ValueError("Screening checkpoint no longer matches the original epoch budget")
        check_resume_checkpoint(checkpoint, ExperimentSettings(**settings))
        token = uuid.uuid4().hex
        temporary = root / f".copy-{token}"
        destination = root / f"screen-{token}"
        shutil.copytree(original, temporary)
        temporary.replace(destination)
        checkpoints = [destination / "checkpoints" / "latest.pt"]
    if checkpoints:
        run_dir = checkpoints[0].parent.parent
        summary = run_experiment(
            None, root, train_dir=train_dir, valid_dir=valid_dir, resume_run=run_dir,
            overrides=settings,
        )
    else:
        run_root = root / f"attempt-{uuid.uuid4().hex}"
        summary = run_experiment(
            config_path, run_root, train_dir=train_dir, valid_dir=valid_dir,
            overrides=settings,
        )
        run_dir = run_root / summary["run"]
    if summary["epochs"] != epochs:
        raise ValueError("A curve run did not reach the requested epoch budget")
    return {
        "lmbda": lmbda, "run_dir": str(run_dir.resolve()),
        "checkpoint": str((run_dir / "checkpoints" / "best.pt").resolve()),
        "best_epoch": summary["best_epoch"], "wall_time_s": summary["wall_time_s"],
    }


def train_curves(study, *, config_path: Path, train_dir: Path, valid_dir: Path,
                 curves_root: Path, epochs: int, lambda_values=None) -> dict:
    """Continue the selected models and train one independent run per lambda."""
    spec = study.user_attrs["screen_spec"]
    if epochs < spec["settings"]["max_epochs"]:
        raise ValueError("Curve epoch budget cannot be less than the screening budget")
    lambda_values = tuple(LAMBDAS if lambda_values is None else lambda_values)
    if (len(lambda_values) < 4 or len(set(lambda_values)) != len(lambda_values)
            or any(not math.isfinite(value) or value <= 0 for value in lambda_values)
            or SCREEN_LAMBDA not in lambda_values):
        raise ValueError("At least four unique positive lambdas including 0.0067 are required")
    finalists = select_finalists(study)
    selection = {"screen_spec": spec, "finalists": [
        {"trial": trial.number, "params": trial.params, "run_dir": trial.user_attrs["run_dir"]}
        for trial in finalists
    ]}
    curves_root.mkdir(parents=True, exist_ok=True)
    selection_path = curves_root / "selection.json"
    if selection_path.exists():
        previous = json.loads(selection_path.read_text(encoding="utf-8"))
        if (previous.get("finalists") != selection["finalists"] or
            not compatible_screen_spec(previous.get("screen_spec", {}), spec)):
            raise ValueError("Finalist selection changed; use a new study or curves directory")
        if previous != selection:
            _write_json(selection_path, selection)
    else:
        _write_json(selection_path, selection)

    report_path = curves_root / "bd_rate.json"
    if report_path.exists():
        previous_report = json.loads(report_path.read_text(encoding="utf-8"))
        if previous_report.get("status") != "stale":
            previous_report["last_completed_status"] = previous_report.get("status")
        previous_report.update(status="stale", pending_epochs=epochs)
        _write_json(report_path, previous_report)

    groups = {f"trial-{trial.number:06d}": [] for trial in finalists}
    ledger_path = curves_root / "curves.json"
    previous_ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.is_file() else {}
    failures = [point for point in previous_ledger.get("failures", [])
                if point["candidate"] in groups and point["lmbda"] in lambda_values]
    failed_points = {(point["candidate"], point["lmbda"]) for point in failures}
    ledger = {"epochs": epochs, "lambdas": list(lambda_values), "groups": groups,
              "failures": failures, "status": "running"}
    _write_json(ledger_path, ledger)
    for trial in finalists:
        label = f"trial-{trial.number:06d}"
        screen_failure = find_run_failure(Path(trial.user_attrs["run_dir"]))
        for lmbda in lambda_values:
            if (label, lmbda) in failed_points:
                print(f"Skipping {label}, lambda {lmbda:g}: previously failed", flush=True)
                continue
            print(f"Finalist {label}, lambda {lmbda:g}", flush=True)
            root = curves_root / label / f"lambda-{lmbda!r}"
            try:
                if screen_failure is not None:
                    raise screen_failure
                root.mkdir(parents=True, exist_ok=True)
                entry = _train_curve_point(
                    trial, lmbda, root=root, spec=spec, config_path=config_path,
                    train_dir=train_dir, valid_dir=valid_dir, epochs=epochs,
                )
            except NumericalFailure as error:
                failures.append({"candidate": label, "lmbda": lmbda, **error.details})
                print(f"Skipping {label}, lambda {lmbda:g}: {error}", flush=True)
            else:
                groups[label].append(entry)
            _write_json(ledger_path, ledger)
    ledger["status"] = "incomplete" if failures else "ready"
    _write_json(ledger_path, ledger)
    return groups


def evaluate_curves(groups: dict, *, valid_dir: Path, curves_root: Path,
                    repeats: int = 1, warmup: int = 0, cpu_threads: int = 2,
                    jpeg_qualities=None, epoch_budget: int | None = None) -> dict:
    """Evaluate both grouped curves with the shared evaluator on the same images."""
    ledger_path = curves_root / "curves.json"
    ledger = None
    if ledger_path.is_file():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        if "lambdas" in ledger:
            if groups != ledger["groups"] or (epoch_budget is not None and epoch_budget != ledger["epochs"]):
                raise ValueError("Evaluation inputs do not match the saved curve schedule")
            missing = [{"candidate": label, "lmbda": lmbda}
                       for label, entries in groups.items() for lmbda in ledger["lambdas"]
                       if not any(entry["lmbda"] == lmbda for entry in entries)]
            expected = sorted(ledger["lambdas"])
            exact = len(groups) == 2 and all(sorted(entry["lmbda"] for entry in entries) == expected
                                              for entries in groups.values())
            if ledger["status"] != "ready" or not exact or ledger["failures"]:
                report = {"status": "inconclusive", "reason": "Finalist curve schedule is incomplete or inconsistent",
                          "epochs": ledger["epochs"], "missing_points": missing,
                          "failed_points": ledger["failures"]}
                _write_json(curves_root / "bd_rate.json", report)
                return report
    jpeg_qualities = tuple(JPEG_QUALITIES if jpeg_qualities is None else jpeg_qualities)
    if len(jpeg_qualities) < 4 or len(set(jpeg_qualities)) != len(jpeg_qualities):
        raise ValueError("At least four unique JPEG qualities are required")
    snapshots = curves_root / "evaluation_checkpoints"
    snapshots.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "scripts.evaluate", "--image-mode", "folder", "--image-dir", str(valid_dir),
               "--dataset-name", "div2k-validation", "--output-root", str(curves_root / "evaluation"),
               "--lock-file", str(curves_root / "evaluation" / ".worker.lock"),
               "--repeats", str(repeats), "--warmup", str(warmup), "--cpu-threads", str(cpu_threads),
               "--no-bitstreams", "--no-reconstructions",
               "--jpeg-quality", *(str(quality) for quality in jpeg_qualities)]
    report = {"dataset": "div2k-validation", "epochs": epoch_budget, "metrics": RD_METRICS,
              "jpeg_qualities": list(jpeg_qualities),
              "curve_lambdas": {label: [entry["lmbda"] for entry in entries] for label, entries in groups.items()}}
    try:
        images, dimensions = image_inputs(valid_dir)
        selection_path = curves_root / "selection.json"
        selection = json.loads(selection_path.read_text(encoding="utf-8")) if selection_path.is_file() else {}
        spec = selection.get("screen_spec", {})
        if "valid_data" in spec and (data_fingerprint(valid_dir) != spec["valid_data"]
                                     or len(images) != spec["valid_data"]["image_count"]):
            raise ValueError("Full evaluation image set does not match the screening validation data")
        if len(spec.get("grid", [])) == 15 and (len(images) != 100 or spec["train_data"]["image_count"] != 800):
            raise ValueError("The full grid requires 800 training images and all 100 DIV2K validation images")
        names = {}
        checkpoints = {}
        for label, entries in groups.items():
            names[label] = []
            for entry in entries:
                source = Path(entry["checkpoint"])
                digest = file_sha256(source)
                name = f"{label}-lambda-{entry['lmbda']!r}-{digest[:12]}"
                snapshot = snapshots / f"{name}.pt"
                if not snapshot.exists():
                    temporary = snapshots / f".copy-{uuid.uuid4().hex}.tmp"
                    shutil.copy2(source, temporary)
                    if file_sha256(temporary) != digest:
                        raise ValueError(f"Checkpoint changed while copying: {source}")
                    temporary.replace(snapshot)
                elif file_sha256(snapshot) != digest:
                    raise ValueError(f"Checkpoint snapshot mismatch: {snapshot}")
                names[label].append(name)
                checkpoints[name] = digest
                command.extend(("--checkpoint", str(snapshot)))
        subprocess.run(command, cwd=REPOSITORY, check=True)
        eval_root = (curves_root / "evaluation").resolve()
        pointer = eval_root / "last_results_v3.txt"
        output = Path(pointer.read_text(encoding="utf-8").strip()).resolve()
        if not output.is_relative_to(eval_root / "div2k-validation"):
            raise ValueError("Evaluation output is outside the expected DIV2K results folder")
        _, points = read_rd_results(output, images, dimensions, checkpoints, list(jpeg_qualities))
        reference = [points[f"jpeg-q{quality}"] for quality in jpeg_qualities]
        candidates = {label: [points[name] for name in experiments] for label, experiments in names.items()}
        report.update(evaluation_dir=str(output), evaluation_manifest_sha256=file_sha256(output / "manifest.json"),
                      image_count=len(images), jpeg=reference, curves=candidates)
        comparison = compare_curves(reference, candidates)
        best = min(comparison["candidates"], key=lambda name: (comparison["candidates"][name]["bd_rate_percent"], name))
        beats_jpeg = comparison["candidates"][best]["bd_rate_percent"] < 0
        if beats_jpeg and ledger is not None and selection:
            finalist, = [trial for trial in selection["finalists"] if f"trial-{trial['trial']:06d}" == best]
            report["kodak_handoff"] = {
                "candidate": best, "widths": finalist["params"],
                "screen_epochs": spec["settings"]["max_epochs"], "curve_epochs": ledger["epochs"],
                "checkpoints": [
                    {"name": name, "path": str((snapshots / f"{name}.pt").resolve()), "sha256": checkpoints[name],
                     "lmbda": entry["lmbda"], "best_epoch": entry["best_epoch"]}
                    for name, entry in zip(names[best], groups[best])
                ],
            }
        report.update(status="complete", comparison=comparison, best_candidate=best, beats_jpeg=beats_jpeg)
    except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        report.update(status="inconclusive", reason=str(error))
    _write_json(curves_root / "bd_rate.json", report)
    return report