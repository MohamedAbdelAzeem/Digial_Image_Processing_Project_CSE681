"""Bounded synthetic tests for Optuna screening."""

import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import optuna
import pytest
import torch
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from training import tuning  # noqa: E402
from training.stability import NumericalFailure  # noqa: E402
from settings import ExperimentSettings  # noqa: E402


def test_grid_contains_every_aligned_width_pair_once():
    expected = {(width, latent) for width in (32, 64, 96) for latent in (32, 64, 96, 128, 160)}
    assert tuning.SCREEN_GRID == tuple(sorted(expected))
    assert len(tuning.SCREEN_GRID) == 15


def _screen_summary(losses):
    history = [{"epoch": epoch, "val_loss": loss} for epoch, loss in enumerate(losses, 1)]
    best = min(history, key=lambda record: record["val_loss"])
    return {"status": "complete", "epochs": len(losses), "history": history,
            "best_epoch": best["epoch"], "best_validation_loss": best["val_loss"]}


@pytest.mark.parametrize(("losses", "expected"), [
    ((2.5,), 2.5),
    ((4.0, 3.0), 3.5),
    ((3.0, 2.5, 2.8), 2.8),
    ((0.5, 2.5, 3.0, 2.8), 2.8),
])
def test_screen_score_uses_only_final_epochs(losses, expected):
    summary = _screen_summary(losses)
    score, tail = tuning._screen_score(summary, epochs=len(losses))
    assert score == pytest.approx(expected)
    assert tail == summary["history"][-3:]


def test_screen_score_reverses_saved_trial_order():
    trial_13 = _screen_summary([4.0] * 47 + [2.4569, 2.6981, 2.6272])
    trial_20 = _screen_summary([4.0] * 47 + [2.4792, 3.1454, 2.5212])
    assert trial_13["best_validation_loss"] < trial_20["best_validation_loss"]
    assert tuning._screen_score(trial_20, 50)[0] < tuning._screen_score(trial_13, 50)[0]


@pytest.mark.parametrize(("problem", "match"), [
    ("status", "full screening epoch budget"),
    ("budget", "full screening epoch budget"),
    ("short", "one validation record per"),
    ("gap", "one validation record per"),
    ("repeat", "one validation record per"),
    ("nonfinite", "finite losses"),
])
def test_screen_score_rejects_invalid_history(problem, match):
    summary = _screen_summary([4.0, 3.0, 2.0])
    if problem == "status":
        summary["status"] = "stale"
    elif problem == "budget":
        summary["epochs"] = 2
    elif problem == "short":
        summary["history"].pop()
    elif problem == "gap":
        summary["history"][1]["epoch"] = 4
    elif problem == "repeat":
        summary["history"][1]["epoch"] = 1
    else:
        summary["history"][-1]["val_loss"] = float("inf")
    with pytest.raises(ValueError, match=match):
        tuning._screen_score(summary, 3)


def _scored_study(epochs, root=None):
    study = optuna.create_study()
    spec = {"settings": asdict(ExperimentSettings(max_epochs=epochs)),
            "score_method": tuning.SCREEN_SCORE_METHOD, "score_window": tuning.SCREEN_SCORE_WINDOW,
            "grid": [list(pair) for pair in tuning.SCREEN_GRID]}
    if root is not None:
        spec.update(runs_root=str(root), train_dir=str(root / "train"), valid_dir=str(root / "valid"))
    study.set_user_attr("screen_spec", spec)
    return study


def _add_scored_trial(study, root, widths, score, parameter_count, **overrides):
    run_dir = root / f"run-{len(study.trials)}"
    checkpoints = run_dir / "checkpoints"
    checkpoints.mkdir(parents=True)
    (checkpoints / "latest.pt").touch()
    (checkpoints / "best.pt").touch()
    study.add_trial(optuna.trial.create_trial(
        params=dict(zip(("num_channels", "latent_channels"), widths)),
        distributions={name: optuna.distributions.IntDistribution(1, upper)
                       for name, upper in (("num_channels", 127), ("latent_channels", 191))},
        value=score,
        user_attrs={"score_method": tuning.SCREEN_SCORE_METHOD,
                    "screen_epochs": study.user_attrs["screen_spec"]["settings"]["max_epochs"],
                    "grid_pair": list(widths),
                    "parameter_count": parameter_count, "run_dir": str(run_dir),
                    "best_checkpoint": str(checkpoints / "best.pt"), "best_epoch": 1,
                    "best_validation_loss": score,
                    "tail_validation": [{"epoch": 1, "val_loss": score}], **overrides},
    ))


def test_screen_objective_keeps_median_after_interrupted_completion(tmp_path, monkeypatch):
    monkeypatch.setattr(tuning, "SCREEN_GRID", ((32, 32),))
    study = _scored_study(4, tmp_path)
    study.enqueue_trial({"num_channels": 32, "latent_channels": 32}, user_attrs={"grid_pair": [32, 32]})
    summary = _screen_summary([0.5, 2.5, 3.0, 2.8])
    run_dirs = []

    def fake_run(_config, run_root, *, resume_run, overrides, epoch_callback, **_kwargs):
        if resume_run is None:
            run_dir = run_root / "saved"
            checkpoints = run_dir / "checkpoints"
            checkpoints.mkdir(parents=True)
            (checkpoints / "latest.pt").touch()
            (checkpoints / "best.pt").touch()
            epoch_callback(summary["history"][0])
        else:
            run_dir = Path(resume_run)
        run_dirs.append(run_dir)
        return {**summary, "run": run_dir.name, "wall_time_s": 1.0, "settings": overrides}

    def interrupt_tell(*_args, **_kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(tuning, "run_experiment", fake_run)
    monkeypatch.setattr(tuning, "build_scale_hyperprior", lambda _settings: SimpleNamespace(parameters=list))
    options = dict(config_path=tmp_path / "unused.yaml")
    with monkeypatch.context() as interrupted:
        interrupted.setattr(study, "tell", interrupt_tell)
        with pytest.raises(KeyboardInterrupt):
            tuning.run_screen(study, **options)
    assert study.trials[0].state == optuna.trial.TrialState.RUNNING

    tuning.run_screen(study, **options)
    tuning.run_screen(study, **options)
    trial, = tuning.ranked_trials(study)
    assert trial.value == pytest.approx(2.8)
    assert trial.user_attrs["best_validation_loss"] == 0.5
    assert trial.user_attrs["tail_validation"] == summary["history"][-3:]
    assert trial.intermediate_values == {1: 0.5}
    assert run_dirs == [run_dirs[0], run_dirs[0]]


def test_ranked_trials_excludes_ineligible_scores_and_breaks_ties(tmp_path):
    study = _scored_study(1)
    _add_scored_trial(study, tmp_path, (32, 32), 0.1, 1, score_method="best_ever")
    _add_scored_trial(study, tmp_path, (32, 32), 0.2, 1, screen_epochs=2)
    _add_scored_trial(study, tmp_path, (32, 32), 0.3, 1, numerical_failure={"epoch": 1})
    _add_scored_trial(study, tmp_path, (32, 32), 0.5, 20)
    _add_scored_trial(study, tmp_path, (64, 64), 0.5, 10)
    _add_scored_trial(study, tmp_path, (96, 96), 0.5, 10)
    assert [trial.number for trial in tuning.ranked_trials(study)] == [4, 5, 3]
    assert [trial.number for trial in tuning.select_finalists(study)] == [4, 5]
    Path(study.trials[4].user_attrs["run_dir"], "checkpoints", "latest.pt").unlink()
    with pytest.raises(ValueError, match="Finalist trial 4 is missing checkpoint"):
        tuning.select_finalists(study)


def test_best_ever_study_is_incompatible_with_median_scores(tmp_path):
    study = _scored_study(1)
    _add_scored_trial(study, tmp_path, (32, 32), 0.5, 10)
    spec = study.user_attrs["screen_spec"]
    legacy = {"settings": spec["settings"]}
    assert not tuning.compatible_screen_spec(legacy, spec)
    study.set_user_attr("screen_spec", legacy)
    assert not tuning.ranked_trials(study)
    assert study.trials[0].value == 0.5
    with pytest.raises(ValueError, match="Two eligible completed trials"):
        tuning.select_finalists(study)


def test_tuning_reports_the_distinct_width_finalists(tmp_path, monkeypatch, capsys):
    from scripts import tune
    from training import curves

    grid = ((32, 32), (32, 64), (64, 32))
    monkeypatch.setattr(tuning, "SCREEN_GRID", grid)
    monkeypatch.setattr(tune, "SCREEN_GRID", grid)
    study = _scored_study(1)
    for index, (widths, loss) in enumerate(zip(grid, (0.1, 0.3, 0.2))):
        _add_scored_trial(study, tmp_path, widths, loss, index + 1)
    monkeypatch.setattr(tune, "create_screen_study", lambda **_kwargs: study)
    monkeypatch.setattr(tune, "run_screen", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(curves, "train_curves", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(curves, "evaluate_curves", lambda *_args, **_kwargs: {
        "status": "inconclusive", "reason": "test",
    })
    args = SimpleNamespace(
        study="test", data_root=tmp_path, config=tmp_path / "config.yaml",
        epochs=1, device="cpu", workers=0, curve_epochs=1,
        lambdas=None, eval_repeats=1, eval_warmup=0, eval_threads=1, jpeg_quality=None,
    )
    assert tune.run_study(args, tmp_path) == 2
    output = capsys.readouterr().out
    assert "trial=0 " in output
    assert "trial=2 " in output
    assert "trial=1 " not in output
    assert "Screening finished: 3 complete, 0 failed" in output
    assert "median_val_loss=0.100000 final_val_loss=0.100000 best_val_loss=0.100000 best_epoch=1" in output

    Path(study.trials[0].user_attrs["best_checkpoint"]).unlink()
    monkeypatch.setattr(curves, "train_curves", lambda *_args, **_kwargs: pytest.fail("Started Phase 2 too early"))
    with pytest.raises(ValueError, match="Finalist trial 0 is missing checkpoint"):
        tune.run_study(args, tmp_path)
    monkeypatch.setattr(tune, "screen_progress", lambda _study: (2, 0))
    with pytest.raises(ValueError, match="All screening grid pairs must finish"):
        tune.run_study(args, tmp_path)


def test_screen_leaves_operational_error_resumable(tmp_path, monkeypatch):
    monkeypatch.setattr(tuning, "SCREEN_GRID", ((32, 32),))
    study = _scored_study(1, tmp_path)
    widths = {"num_channels": 32, "latent_channels": 32}
    study.enqueue_trial(widths, user_attrs={"grid_pair": [32, 32]})
    interrupted = study.ask()
    attempts = []

    def finish(trial, *, recovering, **_kwargs):
        attempts.append((trial.number, recovering))
        if len(attempts) == 1:
            raise OSError("temporary storage error")
        for name, value in widths.items():
            trial.suggest_int(name, value, value)
        return 0.5

    monkeypatch.setattr(tuning, "_objective", finish)
    config = tmp_path / "config.yaml"
    with pytest.raises(OSError, match="temporary storage error"):
        tuning.run_screen(study, config_path=config)
    assert study.trials[0].state == optuna.trial.TrialState.RUNNING
    tuning.run_screen(study, config_path=config)
    assert attempts == [(interrupted.number, True)] * 2
    assert len(study.trials) == 1
    assert study.trials[0].state == optuna.trial.TrialState.COMPLETE


@pytest.mark.parametrize("recorded_in", ["run", "trial"])
def test_failure_marker_finalizes_interrupted_screen_once(tmp_path, monkeypatch, recorded_in):
    monkeypatch.setattr(tuning, "SCREEN_GRID", ((32, 32),))
    study = _scored_study(1, tmp_path)
    study.enqueue_trial({"num_channels": 32, "latent_channels": 32}, user_attrs={"grid_pair": [32, 32]})
    interrupted = study.ask()
    trial_root = tmp_path / "trial-000000"
    attempt = trial_root / "attempt"
    failure = NumericalFailure("injected collapse", epoch=1, step=5)
    if recorded_in == "run":
        attempt.mkdir(parents=True)
        (attempt / "failure.json").write_text(json.dumps(failure.details), encoding="utf-8")
    else:
        interrupted.set_user_attr("numerical_failure", failure.details)

    def unexpected_run(*_args, **_kwargs):
        pytest.fail("Terminal run must not be resumed")

    monkeypatch.setattr(tuning, "run_experiment", unexpected_run)
    options = dict(config_path=tmp_path / "config.yaml")
    tuning.run_screen(study, **options)
    tuning.run_screen(study, **options)
    trial, = study.trials
    assert trial.state == optuna.trial.TrialState.FAIL
    assert trial.user_attrs["numerical_failure"]["step"] == 5
    assert tuning.screen_progress(study) == (0, 1)
    assert not tuning.ranked_trials(study)


def test_failed_curve_is_skipped_and_comparison_is_inconclusive(tmp_path, monkeypatch):
    from training import curves

    lambdas = (0.0035, 0.0067, 0.013, 0.025)
    study = _scored_study(1)
    finalists = []
    for number in range(2):
        original = tmp_path / f"source-{number}"
        checkpoints = original / "checkpoints"
        checkpoints.mkdir(parents=True)
        widths = {"num_channels": 64 + 32 * number, "latent_channels": 32}
        settings = tuning.grid_run_settings(study.user_attrs["screen_spec"], widths, lmbda=0.0067, epochs=1)
        torch.save({"format_version": 1, "settings": settings, "epoch": 1,
                    "step": 1, "history": [{"epoch": 1, "step": 1, "val_loss": 2.0}]},
                   checkpoints / "latest.pt")
        finalists.append(SimpleNamespace(number=number, params=widths, user_attrs={"run_dir": str(original)}))
    monkeypatch.setattr(curves, "select_finalists", lambda _study: finalists)
    attempted = []

    def simulate_run(_config, root, *, overrides, resume_run=None, **_kwargs):
        point = root if resume_run else root.parent
        key = (point.parent.name, point.name)
        attempted.append(key)
        assert overrides["learning_rate"] == 0.0001 and overrides["aux_learning_rate"] == 0.001
        assert overrides["max_grad_norm"] is None and overrides["max_steps"] is None
        assert overrides["num_channels"] == finalists[int(point.parent.name.split("-")[-1])].params["num_channels"]
        assert overrides["latent_channels"] == 32
        assert overrides["lmbda"] == float(point.name.split("-")[-1]) and overrides["max_epochs"] == 2
        if overrides["lmbda"] == 0.0067:
            assert resume_run is not None and resume_run.name.startswith("screen-") and _config is None
        directory = resume_run or root / "run"
        directory.mkdir(parents=True, exist_ok=True)
        if key == ("trial-000000", "lambda-0.0035"):
            error = NumericalFailure("injected collapse", epoch=1, step=5)
            (directory / "failure.json").write_text(json.dumps(error.details), encoding="utf-8")
            raise error
        (directory / "checkpoints").mkdir(exist_ok=True)
        (directory / "checkpoints" / "latest.pt").touch()
        return {"run": directory.name, "epochs": overrides["max_epochs"], "best_epoch": 1,
                "wall_time_s": 1.0}

    def unexpected_evaluation(*_args, **_kwargs):
        pytest.fail("An incomplete schedule must not invoke the evaluator")

    monkeypatch.setattr(curves, "run_experiment", simulate_run)
    monkeypatch.setattr(curves.subprocess, "run", unexpected_evaluation)
    options = dict(config_path=tmp_path / "config.yaml", train_dir=tmp_path, valid_dir=tmp_path,
                   curves_root=tmp_path / "curves", epochs=2, lambda_values=lambdas)
    for expected_attempts in (8, 15):
        groups = curves.train_curves(study, **options)
        assert len(attempted) == expected_attempts
        assert list(map(len, groups.values())) == [3, 4]
        report = curves.evaluate_curves(groups, valid_dir=tmp_path, curves_root=options["curves_root"])
        assert report["status"] == "inconclusive" and "best_candidate" not in report
        assert report["missing_points"] == [{"candidate": "trial-000000", "lmbda": 0.0035}]
        assert report["failed_points"][0]["reason"] == "injected collapse"
        for marker in options["curves_root"].rglob("failure.json"):
            marker.unlink()
    assert attempted.count(("trial-000000", "lambda-0.0035")) == 1


@pytest.mark.parametrize(("setting", "value"), [
    ("learning_rate", 0.0002), ("aux_learning_rate", 0.002), ("max_grad_norm", 1.0),
])
def test_curve_rejects_mismatched_screening_recipe_before_copy(tmp_path, monkeypatch, setting, value):
    from training import curves

    spec = _scored_study(1).user_attrs["screen_spec"]
    widths = {"num_channels": 96, "latent_channels": 32}
    original = tmp_path / "screening"
    checkpoints = original / "checkpoints"
    checkpoints.mkdir(parents=True)
    saved_settings = tuning.grid_run_settings(spec, widths, lmbda=tuning.SCREEN_LAMBDA, epochs=1)
    saved_settings[setting] = value
    torch.save({"format_version": 1, "settings": saved_settings, "epoch": 1, "step": 1,
                "history": [{"epoch": 1, "step": 1, "val_loss": 2.0}]}, checkpoints / "latest.pt")
    trial = SimpleNamespace(params=widths, user_attrs={"run_dir": str(original)})
    point = tmp_path / "curve"
    point.mkdir()
    monkeypatch.setattr(curves, "run_experiment", lambda *_args, **_kwargs: pytest.fail("Mismatched recipe"))
    with pytest.raises(ValueError, match=setting):
        curves._train_curve_point(trial, tuning.SCREEN_LAMBDA, root=point, spec=spec,
                                  config_path=tmp_path / "unused.yaml", train_dir=tmp_path, valid_dir=tmp_path,
                                  epochs=2)
    assert not list(point.iterdir())


def test_evaluation_checkpoint_copy_can_resume_after_interruption(tmp_path, monkeypatch):
    from training import curves

    source = tmp_path / "best.pt"
    source.write_bytes(b"valid checkpoint")
    Image.new("RGB", (192, 192)).save(tmp_path / "image.png")
    groups = {"trial-000000": [{"checkpoint": str(source), "lmbda": 0.0067}]}
    original_copy = curves.shutil.copy2

    def interrupt_copy(_source, destination):
        Path(destination).write_bytes(b"partial")
        raise KeyboardInterrupt()

    monkeypatch.setattr(curves.shutil, "copy2", interrupt_copy)
    with pytest.raises(KeyboardInterrupt):
        curves.evaluate_curves(groups, valid_dir=tmp_path, curves_root=tmp_path / "curves")
    snapshots = tmp_path / "curves" / "evaluation_checkpoints"
    assert not list(snapshots.glob("*.pt"))

    monkeypatch.setattr(curves.shutil, "copy2", original_copy)
    def stop_after_copy(*_args, **_kwargs):
        raise RuntimeError("evaluation reached")
    monkeypatch.setattr(curves.subprocess, "run", stop_after_copy)
    with pytest.raises(RuntimeError, match="evaluation reached"):
        curves.evaluate_curves(groups, valid_dir=tmp_path, curves_root=tmp_path / "curves")
    assert next(snapshots.glob("*.pt")).read_bytes() == source.read_bytes()


@pytest.mark.parametrize("scenario", ["negative", "nonnegative", "missing", "wrong_hash"])
def test_evaluate_curves_selects_best_candidate_with_shared_jpeg(tmp_path, monkeypatch, scenario):
    import pandas as pd
    from evaluation.rd_results import file_sha256
    from training import curves

    image = tmp_path / "image.png"
    Image.new("RGB", (200, 200)).save(image)
    groups = {}
    for label in ("trial-000000", "trial-000001"):
        groups[label] = []
        for index, lmbda in enumerate(curves.LAMBDAS):
            source = tmp_path / label / f"model-{index}.pt"
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(f"{label}-{index}".encode())
            groups[label].append({"checkpoint": str(source), "lmbda": lmbda, "best_epoch": 140})
    curves_root = tmp_path / "curves"
    curves_root.mkdir()
    (curves_root / "curves.json").write_text(json.dumps({
        "lambdas": list(curves.LAMBDAS), "groups": groups, "epochs": 150, "status": "ready", "failures": [],
    }), encoding="utf-8")
    (curves_root / "selection.json").write_text(json.dumps({
        "screen_spec": {"settings": {"max_epochs": 50}},
        "finalists": [{"trial": index, "params": {"num_channels": width, "latent_channels": 32}}
                      for index, width in enumerate((32, 96))],
    }), encoding="utf-8")
    rates = (0.2, 0.3, 0.45, 0.65, 0.95, 1.4)
    quality = (27, 28, 29, 30, 31, 32)

    def write_point(output, name, rate, psnr, definition):
        folder = output / name
        folder.mkdir(parents=True)
        pd.DataFrame([{"avg_bpp": rate, "avg_psnr_db": psnr}]).to_csv(folder / "summary.csv", index=False)
        if not (scenario == "missing" and name == "jpeg-q10"):
            pd.DataFrame([{"codec": name, "image": image.name, "width": 200, "height": 200,
                           "compressed_bytes": round(rate * 5000), "size_definition": definition,
                           "bpp": rate, "psnr_db": psnr}]).to_csv(folder / "per_image_results.csv", index=False)

    def evaluate(command, **_kwargs):
        output_root = Path(command[command.index("--output-root") + 1])
        output = output_root / "div2k-validation" / "synthetic"
        snapshots = [Path(command[index + 1]) for index, value in enumerate(command) if value == "--checkpoint"]
        for index, jpeg_quality in enumerate(curves.JPEG_QUALITIES):
            write_point(output, f"jpeg-q{jpeg_quality}", rates[index], quality[index], "actual_jpeg_file_bytes")
        for index, snapshot in enumerate(snapshots):
            position = index % len(rates)
            factor = (1.1 if scenario == "nonnegative" else 0.8) if snapshot.stem.startswith("trial-000000-") else 1.2
            write_point(output, snapshot.stem, rates[position] * factor, quality[position],
                        "sh01_complete_bitstream_including_header")
        (output / "manifest.json").write_text(json.dumps({
            "images": [{"name": image.name, "sha256": file_sha256(image)}],
            "checkpoints": [{"name": path.stem, "sha256": "wrong" if scenario == "wrong_hash" else file_sha256(path)}
                            for path in snapshots],
            "jpeg_qualities": list(curves.JPEG_QUALITIES),
        }), encoding="utf-8")
        (output_root / "last_results_v3.txt").write_text(str(output), encoding="utf-8")

    monkeypatch.setattr(curves.subprocess, "run", evaluate)
    report = curves.evaluate_curves(
        groups, valid_dir=tmp_path, curves_root=curves_root, epoch_budget=150,
    )
    if scenario in ("missing", "wrong_hash"):
        assert report["status"] == "inconclusive"
        assert ("jpeg-q10" if scenario == "missing" else "manifest checkpoints") in report["reason"]
        assert "best_candidate" not in report and "kodak_handoff" not in report
        return
    assert report["status"] == "complete"
    assert report["epochs"] == 150
    assert report["best_candidate"] == "trial-000000"
    assert report["comparison"]["candidates"]["trial-000000"]["bd_rate_percent"] == pytest.approx(
        10 if scenario == "nonnegative" else -20,
    )
    assert report["comparison"]["candidates"]["trial-000001"]["bd_rate_percent"] == pytest.approx(20)
    assert report["beats_jpeg"] == (scenario == "negative")
    if scenario == "nonnegative":
        assert "kodak_handoff" not in report
    else:
        handoff = report["kodak_handoff"]
        assert handoff["candidate"] == report["best_candidate"]
        assert handoff["widths"] == {"num_channels": 32, "latent_channels": 32}
        assert [point["lmbda"] for point in handoff["checkpoints"]] == list(curves.LAMBDAS)
        assert all(file_sha256(Path(point["path"])) == point["sha256"] for point in handoff["checkpoints"])


def test_previous_bd_rate_is_marked_stale_before_extending(tmp_path, monkeypatch):
    from training import curves

    study = SimpleNamespace(user_attrs={"screen_spec": {"settings": {
        "max_epochs": 1, "device": "cpu", "num_workers": 0,
    }}})
    finalist = SimpleNamespace(number=0, params={"num_channels": 32, "latent_channels": 32},
                               user_attrs={"run_dir": str(tmp_path / "run")})
    monkeypatch.setattr(curves, "select_finalists", lambda _study: [finalist])
    curve_root = tmp_path / "curves"
    curve_root.mkdir()
    report_path = curve_root / "bd_rate.json"
    report_path.write_text(json.dumps({"status": "complete", "best_candidate": "trial-000000"}))

    def interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(curves, "run_experiment", interrupt)
    with pytest.raises(KeyboardInterrupt):
        curves.train_curves(
            study, config_path=tmp_path / "config.yaml", train_dir=tmp_path,
            valid_dir=tmp_path, curves_root=curve_root, epochs=2,
        )
    report = json.loads(report_path.read_text())
    assert report["status"] == "stale"
    assert report["pending_epochs"] == 2
    assert report["last_completed_status"] == "complete"
    assert report["best_candidate"] == "trial-000000"


@pytest.fixture
def grid_options(tmp_path):
    train_dir, valid_dir = tmp_path / "train", tmp_path / "valid"
    for folder in (train_dir, valid_dir):
        folder.mkdir()
        (folder / "image.png").touch()
    config = tmp_path / "conflicting.yaml"
    config.write_text(yaml.safe_dump({
        "num_channels": 8, "latent_channels": 8, "learning_rate": 0.002, "aux_learning_rate": 0.01,
        "max_grad_norm": 1.0, "seed": 9,
    }), encoding="utf-8")
    return dict(config_path=config, train_dir=train_dir, valid_dir=valid_dir, runs_root=tmp_path / "runs",
                storage_path=tmp_path / "study.sqlite3", study_name="grid", epochs=50, device="cpu", workers=0)


def test_grid_finishes_unique_pairs_after_partial_enrollment(grid_options, monkeypatch):
    enqueue = optuna.study.Study.enqueue_trial

    def interrupt_enrollment(study, *args, **kwargs):
        if len(study.trials) == 4:
            raise KeyboardInterrupt()
        return enqueue(study, *args, **kwargs)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(optuna.study.Study, "enqueue_trial", interrupt_enrollment)
        with pytest.raises(KeyboardInterrupt):
            tuning.create_screen_study(**grid_options)

    study = tuning.create_screen_study(**grid_options)
    assert [trial.user_attrs["grid_pair"] for trial in study.trials] == [list(pair) for pair in tuning.SCREEN_GRID]
    claimed = study.ask()
    assert claimed.number == 0 and not claimed.params
    study = tuning.create_screen_study(**grid_options)
    attempted = []

    def fake_run(config_path, root, *, overrides, resume_run, **_kwargs):
        assert resume_run is None
        settings = tuning.load_settings(config_path, overrides)
        pair = (settings.num_channels, settings.latent_channels)
        attempted.append(pair)
        assert (settings.learning_rate, settings.aux_learning_rate, settings.max_grad_norm) == (0.0001, 0.001, None)
        assert (settings.lmbda, settings.max_epochs, settings.max_steps, settings.seed) == (0.0067, 50, None, 9)
        if pair == (32, 32):
            raise NumericalFailure("injected collapse", epoch=1, step=1)
        (root / "saved" / "checkpoints").mkdir(parents=True)
        for name in ("latest.pt", "best.pt"):
            (root / "saved" / "checkpoints" / name).touch()
        return {**_screen_summary([2.0] * 50), "run": "saved", "wall_time_s": 1.0,
                "settings": asdict(settings)}

    def unexpected_sampling(*_args, **_kwargs):
        pytest.fail("A fixed grid must not draw a width or a learning rate")

    monkeypatch.setattr(type(study.sampler), "sample_independent", unexpected_sampling)
    monkeypatch.setattr(tuning, "run_experiment", fake_run)
    monkeypatch.setattr(tuning, "build_scale_hyperprior", lambda _settings: SimpleNamespace(parameters=list))
    tuning.run_screen(study, config_path=grid_options["config_path"])
    reopened = tuning.create_screen_study(**grid_options)
    tuning.run_screen(reopened, config_path=grid_options["config_path"])
    assert attempted == list(tuning.SCREEN_GRID)
    assert len(reopened.trials) == 15 and tuning.screen_progress(reopened) == (14, 1)
    assert reopened.trials[0].number == claimed.number
    assert reopened.trials[0].user_attrs["numerical_failure"]["reason"] == "injected collapse"
    assert len(tuning.select_finalists(reopened)) == 2


@pytest.mark.parametrize(("problem", "match"), [
    ("missing", "missing screening grid pairs"),
    ("duplicate", "off-grid or duplicate pair"),
    ("off_grid", "off-grid or duplicate pair"),
    ("unassigned", "no valid grid pair"),
    ("mismatch", "parameters do not match"),
])
def test_invalid_grid_cannot_start_screening(tmp_path, monkeypatch, problem, match):
    study = _scored_study(1, tmp_path)
    widths = {"num_channels": 32, "latent_channels": 32}
    study.enqueue_trial(widths, user_attrs={"grid_pair": [32, 32]})
    if problem == "duplicate":
        study.enqueue_trial(widths, user_attrs={"grid_pair": [32, 32]})
    elif problem == "off_grid":
        study.enqueue_trial(widths, user_attrs={"grid_pair": [32, 48]})
    elif problem == "unassigned":
        study.enqueue_trial(widths)
    elif problem == "mismatch":
        claimed = study.ask()
        claimed.set_user_attr("grid_pair", [32, 64])
        claimed.suggest_int("latent_channels", 32, 32)

    def unexpected_run(*_args, **_kwargs):
        pytest.fail("An invalid grid must not start a run")

    monkeypatch.setattr(tuning, "_objective", unexpected_run)
    with pytest.raises(ValueError, match=match):
        tuning.run_screen(study, config_path=tmp_path / "unused.yaml")


@pytest.fixture
def limited_torch_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("interruption", ["before", "after", "between_saves", "stale_best"])
def test_screen_interrupt_resumes_from_saved_epoch(tmp_path, monkeypatch, limited_torch_threads, interruption):
    root = tmp_path / "data"
    for folder in ("DIV2K_train_HR", "DIV2K_valid_HR"):
        path = root / folder
        path.mkdir(parents=True)
        Image.new("RGB", (64, 64), (80, 120, 150)).save(path / "image.png")
    config = tmp_path / "tiny.yaml"
    config.write_text(yaml.safe_dump({
        "crop_size": 64, "batch_size": 1, "seed": 0,
        "max_steps": None, "max_epochs": 2, "num_workers": 0, "device": "cpu",
    }), encoding="utf-8")
    monkeypatch.setattr(tuning, "SCREEN_GRID", ((8, 8),))
    options = dict(
        config_path=config, train_dir=root / "DIV2K_train_HR", valid_dir=root / "DIV2K_valid_HR",
        runs_root=tmp_path / "runs", storage_path=tmp_path / "study.sqlite3",
        study_name="interrupted", epochs=2, device="cpu", workers=0,
    )
    study = tuning.create_screen_study(**options)
    original_run = tuning.run_experiment
    from training import engine
    original_save = engine.save_checkpoint
    if interruption == "stale_best":
        losses = iter((0.8, 0.7))
        monkeypatch.setattr(
            engine, "validate",
            lambda *_args: {"loss": next(losses), "bpp_loss": 0.2, "mse_loss": 0.01},
        )

    def interrupt_best_save(path, **kwargs):
        if Path(path).name == "best.pt" and (interruption == "between_saves" or kwargs["epoch"] == 2):
            raise KeyboardInterrupt()
        return original_save(path, **kwargs)

    def interrupt(*args, epoch_callback, **kwargs):
        if interruption == "before":
            (args[1] / "partial-run").mkdir(parents=True)
            raise KeyboardInterrupt()
        if interruption in ("between_saves", "stale_best"):
            monkeypatch.setattr(engine, "save_checkpoint", interrupt_best_save)
            return original_run(*args, epoch_callback=epoch_callback, **kwargs)
        def stop_after_checkpoint(record):
            epoch_callback(record)
            raise KeyboardInterrupt()
        return original_run(*args, epoch_callback=stop_after_checkpoint, **kwargs)

    monkeypatch.setattr(tuning, "run_experiment", interrupt)
    with pytest.raises(KeyboardInterrupt):
        tuning.run_screen(study, config_path=config)
    assert study.trials[0].state == optuna.trial.TrialState.RUNNING
    from training.checkpoint import load_checkpoint
    checkpoints = list((tmp_path / "runs").rglob("checkpoints/latest.pt"))
    if interruption != "before":
        assert load_checkpoint(checkpoints[0])["epoch"] == (2 if interruption == "stale_best" else 1)
        if interruption == "between_saves":
            assert not (checkpoints[0].parent / "best.pt").exists()
        if interruption == "stale_best":
            assert load_checkpoint(checkpoints[0].parent / "best.pt")["epoch"] == 1
    else:
        assert not checkpoints
    monkeypatch.setattr(tuning, "run_experiment", original_run)
    monkeypatch.setattr(engine, "save_checkpoint", original_save)
    reopened = tuning.create_screen_study(**options)
    tuning.run_screen(reopened, config_path=config)
    assert len(reopened.trials) == 1
    assert reopened.trials[0].state == optuna.trial.TrialState.COMPLETE
    checkpoint = next((tmp_path / "runs").rglob("checkpoints/latest.pt"))
    assert load_checkpoint(checkpoint)["epoch"] == 2
    assert (checkpoint.parent / "best.pt").is_file()
    if interruption == "stale_best":
        assert load_checkpoint(checkpoint.parent / "best.pt")["epoch"] == 2


def test_grid_rejects_legacy_study_without_reenrolling(grid_options):
    storage = f"sqlite:///{grid_options['storage_path'].as_posix()}"
    old = optuna.create_study(study_name=grid_options["study_name"], storage=storage)
    old.set_user_attr("screen_spec", {"version": 1, "sampler_seed": 0})
    old.enqueue_trial({"num_channels": 32, "latent_channels": 48})
    failed = old.ask()
    old.tell(failed, state=optuna.trial.TrialState.FAIL)
    before = old.trials
    with pytest.raises(ValueError, match="use a new study name"):
        tuning.create_screen_study(**grid_options)
    assert old.trials == before
    assert old.user_attrs["screen_spec"] == {"version": 1, "sampler_seed": 0}


def test_screen_runs_and_reopens_without_repeating_trials(tmp_path, monkeypatch, limited_torch_threads):
    root = tmp_path / "data"
    for folder in ("DIV2K_train_HR", "DIV2K_valid_HR"):
        path = root / folder
        path.mkdir(parents=True)
        Image.new("RGB", (192, 192), (80, 120, 150)).save(path / "image.png")
    config = tmp_path / "tiny.yaml"
    config.write_text(yaml.safe_dump({
        "crop_size": 64, "batch_size": 1, "seed": 0,
        "max_steps": None, "max_epochs": 1, "num_workers": 0, "device": "cpu",
    }), encoding="utf-8")
    monkeypatch.setattr(tuning, "SCREEN_GRID", ((8, 8), (12, 12)))
    options = dict(
        config_path=config, train_dir=root / "DIV2K_train_HR", valid_dir=root / "DIV2K_valid_HR",
        runs_root=tmp_path / "runs", storage_path=tmp_path / "study.sqlite3",
        study_name="synthetic", epochs=1, device="cpu", workers=0,
    )
    study = tuning.create_screen_study(**options)
    tuning.run_screen(study, config_path=config)
    assert tuning.screen_progress(study) == (2, 0)
    trial = study.trials[0]
    assert trial.params["num_channels"] == 8
    assert trial.params["latent_channels"] == 8
    assert trial.intermediate_values.keys() == {1}
    assert Path(trial.user_attrs["best_checkpoint"]).is_file()
    reopened = tuning.create_screen_study(**options)
    tuning.run_screen(reopened, config_path=config)
    assert reopened.trials == study.trials
    assert len(tuning.ranked_trials(reopened)) == 2
    assert len({trial.user_attrs["run_dir"] for trial in tuning.ranked_trials(reopened)}) == 2
    from training import curves
    monkeypatch.setattr(curves, "LAMBDAS", (0.0035, 0.0067, 0.013, 0.025))
    monkeypatch.setattr(curves, "JPEG_QUALITIES", (10, 20, 30, 50))
    curve_root = tmp_path / "curves"
    original_curve_run = curves.run_experiment

    def interrupt_before_checkpoint(_config, run_root, **_kwargs):
        (run_root / "partial-run").mkdir(parents=True)
        raise KeyboardInterrupt()

    monkeypatch.setattr(curves, "run_experiment", interrupt_before_checkpoint)
    with pytest.raises(KeyboardInterrupt):
        curves.train_curves(
            reopened, config_path=config, train_dir=options["train_dir"],
            valid_dir=options["valid_dir"], curves_root=curve_root, epochs=1,
        )
    assert list(curve_root.rglob("partial-run"))
    def interrupt_after_checkpoint(*args, **kwargs):
        def stop_after_checkpoint(_record):
            raise KeyboardInterrupt()
        return original_curve_run(*args, epoch_callback=stop_after_checkpoint, **kwargs)

    monkeypatch.setattr(curves, "run_experiment", interrupt_after_checkpoint)
    with pytest.raises(KeyboardInterrupt):
        curves.train_curves(
            reopened, config_path=config, train_dir=options["train_dir"],
            valid_dir=options["valid_dir"], curves_root=curve_root, epochs=1,
        )
    assert list(curve_root.rglob("checkpoints/latest.pt"))
    monkeypatch.setattr(curves, "run_experiment", original_curve_run)
    original_copy = curves.shutil.copytree

    def interrupt_copy(source, destination, **kwargs):
        if Path(destination).name.startswith(".copy-"):
            partial = Path(destination) / "checkpoints"
            partial.mkdir(parents=True)
            (partial / "latest.pt").write_bytes(b"incomplete")
            raise KeyboardInterrupt()
        return original_copy(source, destination, **kwargs)

    monkeypatch.setattr(curves.shutil, "copytree", interrupt_copy)
    with pytest.raises(KeyboardInterrupt):
        curves.train_curves(
            reopened, config_path=config, train_dir=options["train_dir"],
            valid_dir=options["valid_dir"], curves_root=curve_root, epochs=1,
        )
    monkeypatch.setattr(curves.shutil, "copytree", original_copy)
    groups = curves.train_curves(
        reopened, config_path=config, train_dir=options["train_dir"],
        valid_dir=options["valid_dir"], curves_root=curve_root, epochs=1,
    )
    assert len(groups) == 2
    assert all(len(entries) == 4 for entries in groups.values())
    assert all(Path(entry["checkpoint"]).is_file() for entries in groups.values() for entry in entries)
    original = [Path(trial.user_attrs["best_checkpoint"]) for trial in tuning.ranked_trials(reopened)]
    original_hashes = [tuning.hashlib.sha256(path.read_bytes()).hexdigest() for path in original]
    selection_path = curve_root / "selection.json"
    selection = selection_path.read_bytes()
    groups = curves.train_curves(
        reopened, config_path=config, train_dir=options["train_dir"],
        valid_dir=options["valid_dir"], curves_root=curve_root, epochs=2,
    )
    assert [tuning.hashlib.sha256(path.read_bytes()).hexdigest() for path in original] == original_hashes
    assert selection_path.read_bytes() == selection
    assert json.loads(selection_path.read_text())["screen_spec"] == reopened.user_attrs["screen_spec"]
    assert all(
        tuning.load_settings(Path(entry["run_dir"]) / "config.yaml").max_epochs == 2
        for entries in groups.values() for entry in entries
    )
    report = curves.evaluate_curves(groups, valid_dir=options["valid_dir"], curves_root=curve_root)
    assert report["status"] in ("complete", "inconclusive")
    assert len(report["curves"]) == 2
    assert (curve_root / "bd_rate.json").is_file()
    with pytest.raises(ValueError, match="Study settings"):
        tuning.create_screen_study(**{**options, "epochs": 2})


def test_tuning_cli_all_on_synthetic_images(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    root = tmp_path / "data"
    for folder in ("DIV2K_train_HR", "DIV2K_valid_HR"):
        path = root / folder
        path.mkdir(parents=True)
        Image.new("RGB", (192, 192), (80, 120, 150)).save(path / "image.png")
    config = tmp_path / "tiny.yaml"
    config.write_text(yaml.safe_dump({
        "crop_size": 64, "batch_size": 1, "seed": 0,
        "max_steps": None, "max_epochs": 1, "num_workers": 0, "device": "cpu",
    }), encoding="utf-8")
    output = tmp_path / "output"
    command = [
        sys.executable, "-c",
        "from scripts import tune; from training import tuning; "
        "tune.SCREEN_GRID = tuning.SCREEN_GRID = ((8, 8), (12, 12)); raise SystemExit(tune.main())",
        "--epochs", "1", "--curve-epochs", "1", "--config", str(config),
        "--data-root", str(root), "--output-root", str(output), "--eval-threads", "1",
    ]
    process = subprocess.run(
        command, cwd=repository, capture_output=True, text=True, timeout=180,
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    )
    assert process.returncode in (0, 2), process.stdout + process.stderr
    result = json.loads((output / "compact-grid32-v1" / "curves" / "bd_rate.json").read_text())
    assert result["status"] in ("complete", "inconclusive")
    assert len(result["curves"]) == 2
    assert len(result["jpeg"]) == 6
    assert all(len(points) == 6 for points in result["curves"].values())
    groups = json.loads((output / "compact-grid32-v1" / "curves" / "curves.json").read_text())["groups"]
    assert all({entry["lmbda"] for entry in entries} ==
               {0.0035, 0.0067, 0.013, 0.025, 0.0483, 0.0932} for entries in groups.values())


def test_tuning_cli_rejects_bad_budget_before_creating_study(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    output = tmp_path / "output"
    process = subprocess.run(
        [sys.executable, "-m", "scripts.tune",
         "--epochs", "2", "--curve-epochs", "1", "--output-root", str(output),
         "--data-root", str(tmp_path / "missing")],
        cwd=repository, capture_output=True, text=True, timeout=60,
    )
    assert process.returncode != 0
    assert "curve-epochs cannot be less" in process.stderr
    assert not output.exists()


def test_tuning_cli_rejects_removed_options(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    for option in ("--trials", "--retry-trial", "--phase", "--sampler-seed"):
        process = subprocess.run(
            [sys.executable, "-m", "scripts.tune", option, "1", "--data-root", str(tmp_path / "missing"),
             "--output-root", str(tmp_path / "output")],
            cwd=repository, capture_output=True, text=True, timeout=60,
        )
        assert process.returncode != 0
        assert "unrecognized arguments" in process.stderr


def test_tuning_cli_rejects_concurrent_study(tmp_path):
    from filelock import FileLock

    repository = Path(__file__).resolve().parents[1]
    output = tmp_path / "output"
    output.mkdir()
    with FileLock(str(output / "compact-grid32-v1.lock"), timeout=0):
        process = subprocess.run(
            [sys.executable, "-m", "scripts.tune", "--output-root", str(output), "--data-root", str(tmp_path / "missing")],
            cwd=repository, capture_output=True, text=True, timeout=60,
        )
    assert process.returncode != 0
    assert "already using this study" in process.stderr
    assert not (output / "studies.sqlite3").exists()