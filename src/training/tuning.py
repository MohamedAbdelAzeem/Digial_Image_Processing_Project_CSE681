"""Persistent Optuna screening for compact scale-hyperprior experiments."""

import dataclasses
import hashlib
import math
import platform
from pathlib import Path
from statistics import median

import compressai
import optuna
import torch

from models.hyperprior import build_scale_hyperprior
from settings import ExperimentSettings, load_settings
from training.checkpoint import data_fingerprint
from training.run import find_run_failure, run_experiment
from training.stability import POLICY_VERSION, NumericalFailure

SCREEN_GRID = tuple((num_channels, latent_channels)
                    for num_channels in range(32, 128, 32)
                    for latent_channels in range(32, 192, 32))
WIDTH_KEYS = ("num_channels", "latent_channels")
SCREEN_LAMBDA = 0.0067
SCREEN_OPTIMIZER = {"learning_rate": 1e-4, "aux_learning_rate": 1e-3, "max_grad_norm": None}
SCREEN_SCORE_METHOD = "median_final_validation_loss_v1"
SCREEN_SCORE_WINDOW = 3
REPOSITORY = Path(__file__).resolve().parents[2]


def _source_hashes() -> dict[str, str]:
    names = (
        "src/settings.py", "src/data/dataset.py", "src/models/hyperprior.py",
        "src/training/checkpoint.py", "src/training/engine.py", "src/training/run.py",
        "src/training/tuning.py", "src/training/stability.py",
    )
    return {name: hashlib.sha256((REPOSITORY / name).read_bytes()).hexdigest() for name in names}


def compatible_screen_spec(previous: dict, current: dict) -> bool:
    """Do not mix trials from different recipes, grids or source revisions."""
    return previous == current


def _grid_trials(study: optuna.Study) -> dict[tuple[int, int], optuna.trial.FrozenTrial]:
    spec = study.user_attrs.get("screen_spec", {})
    if spec.get("grid") != [list(pair) for pair in SCREEN_GRID]:
        raise ValueError("Study does not use this screening grid; use a new study name")
    trials = {}
    states = optuna.trial.TrialState
    for trial in study.trials:
        assigned = trial.user_attrs.get("grid_pair")
        if not isinstance(assigned, list) or not all(type(width) is int for width in assigned):
            raise ValueError(f"Trial {trial.number} has no valid grid pair")
        pair = tuple(assigned)
        if pair not in SCREEN_GRID or pair in trials:
            raise ValueError(f"Trial {trial.number} has an off-grid or duplicate pair: {pair}")
        if trial.state not in (states.WAITING, states.RUNNING, states.COMPLETE, states.FAIL):
            raise ValueError(f"Unexpected state for grid trial {trial.number}: {trial.state.name}")
        expected = dict(zip(WIDTH_KEYS, pair))
        if (any(expected.get(name) != value for name, value in trial.params.items())
                or (trial.state == states.COMPLETE and trial.params != expected)):
            raise ValueError(f"Trial {trial.number} parameters do not match its assigned grid pair")
        trials[pair] = trial
    return trials


def screen_progress(study: optuna.Study) -> tuple[int, int]:
    """Return completed and failed counts only for a fully enrolled grid."""
    trials = _grid_trials(study)
    if set(trials) != set(SCREEN_GRID):
        raise ValueError("The study is missing screening grid pairs")
    states = optuna.trial.TrialState
    return (sum(trial.state == states.COMPLETE for trial in trials.values()),
            sum(trial.state == states.FAIL for trial in trials.values()))


def grid_run_settings(spec: dict, widths: dict, *, lmbda: float, epochs: int) -> dict:
    """Use the frozen study recipe, varying only widths, lambda and epoch budget."""
    return {**spec["settings"], **{name: widths[name] for name in WIDTH_KEYS},
            "lmbda": lmbda, "max_epochs": epochs}


def create_screen_study(
    *, config_path: Path, train_dir: Path, valid_dir: Path, runs_root: Path,
    storage_path: Path, study_name: str, epochs: int, device: str, workers: int,
) -> optuna.Study:
    """Create or reopen a study only when its data, settings and code match."""
    if epochs < 1 or workers < 0:
        raise ValueError("epochs must be positive; workers must be non-negative")
    train_dir, valid_dir = train_dir.resolve(), valid_dir.resolve()
    if not train_dir.is_dir() or not valid_dir.is_dir():
        raise FileNotFoundError("Both training and validation image directories must exist")
    if train_dir.is_relative_to(valid_dir) or valid_dir.is_relative_to(train_dir):
        raise ValueError("Training and validation directories must not overlap")
    fixed = load_settings(config_path, {
        "lmbda": SCREEN_LAMBDA, "max_epochs": epochs, "max_steps": None,
        "device": device, "num_workers": workers, **SCREEN_OPTIMIZER,
    })
    train_data, valid_data = data_fingerprint(train_dir), data_fingerprint(valid_dir)
    if not train_data["image_count"] or not valid_data["image_count"]:
        raise ValueError("Training and validation directories must contain images")
    spec = {
        "version": 2, "stability_policy": POLICY_VERSION,
        "score_method": SCREEN_SCORE_METHOD, "score_window": SCREEN_SCORE_WINDOW,
        "grid": [list(pair) for pair in SCREEN_GRID],
        "settings": {name: value for name, value in dataclasses.asdict(fixed).items() if name not in WIDTH_KEYS},
        "train_dir": str(train_dir), "valid_dir": str(valid_dir),
        "train_data": train_data, "valid_data": valid_data,
        "runs_root": str(runs_root.resolve()), "source": _source_hashes(),
        "software": {"python": platform.python_version(), "torch": str(torch.__version__),
                 "compressai": str(compressai.__version__), "optuna": str(optuna.__version__)},
    }
    storage_path = storage_path.resolve()
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=study_name, storage=f"sqlite:///{storage_path.as_posix()}",
        direction="minimize", load_if_exists=True,
        pruner=optuna.pruners.NopPruner(),
    )
    previous = study.user_attrs.get("screen_spec")
    if previous is not None and not compatible_screen_spec(previous, spec):
        raise ValueError("Study settings, source, paths or data differ; use a new study name")
    if previous is None:
        if study.trials:
            raise ValueError("Existing study has trials but no screening specification")
        study.set_user_attr("screen_spec", spec)
    registered = _grid_trials(study)
    for pair in SCREEN_GRID:
        if pair not in registered:
            study.enqueue_trial(dict(zip(WIDTH_KEYS, pair)), user_attrs={"grid_pair": list(pair)})
    return study


def _screen_score(summary: dict, epochs: int) -> tuple[float, list[dict]]:
    """Score the last validation epochs of a complete, equal-budget run."""
    if epochs < 1 or summary.get("status") != "complete" or summary.get("epochs") != epochs:
        raise ValueError("Trial did not complete its full screening epoch budget")
    history = summary["history"]
    if len(history) != epochs or any(record["epoch"] != epoch for epoch, record in enumerate(history, 1)):
        raise ValueError("Trial must have one validation record per screening epoch in order")
    if any(not math.isfinite(record["val_loss"]) for record in history):
        raise ValueError("Trial validation history must have finite losses")
    tail = [{"epoch": record["epoch"], "val_loss": record["val_loss"]}
            for record in history[-SCREEN_SCORE_WINDOW:]]
    score = float(median(record["val_loss"] for record in tail))
    if not math.isfinite(score):
        raise ValueError("Trial screening score must be finite")
    return score, tail


def _objective(trial: optuna.Trial, *, config_path: Path, recovering: bool = False) -> float:
    spec = trial.study.user_attrs["screen_spec"]
    assigned = dict(zip(WIDTH_KEYS, trial.user_attrs["grid_pair"]))
    widths = {name: trial.suggest_int(name, width, width) for name, width in assigned.items()}
    if widths != assigned:
        raise ValueError(f"Trial {trial.number} parameters do not match its assigned grid pair")
    epochs = spec["settings"]["max_epochs"]
    overrides = grid_run_settings(spec, widths, lmbda=SCREEN_LAMBDA, epochs=epochs)
    trial_root = Path(spec["runs_root"]) / f"trial-{trial.number:06d}"
    resume_run = None
    if recovering:
        failure = find_run_failure(trial_root)
        if failure is not None:
            raise failure
        checkpoints = list(trial_root.rglob("checkpoints/latest.pt"))
        if len(checkpoints) > 1:
            raise ValueError(f"Multiple checkpoints found for interrupted trial {trial.number}")
        if checkpoints:
            resume_run = checkpoints[0].parent.parent
    trial_root.mkdir(parents=True, exist_ok=recovering)
    run_root = trial_root
    if recovering and not resume_run and any(trial_root.iterdir()):
        attempt = 1
        while (trial_root / f"restart-{attempt}").exists():
            attempt += 1
        run_root = trial_root / f"restart-{attempt}"
    if resume_run:
        print(f"Trial {trial.number}: continuing from {resume_run}", flush=True)
    elif recovering:
        print(f"Trial {trial.number}: no checkpoint found; restarting this trial", flush=True)

    def report(record):
        trial.report(float(record["val_loss"]), step=int(record["epoch"]))

    summary = run_experiment(
        None if resume_run else config_path, run_root, train_dir=spec["train_dir"], valid_dir=spec["valid_dir"],
        overrides=overrides, resume_run=resume_run, epoch_callback=report,
    )
    score, tail = _screen_score(summary, epochs)
    run_dir = Path(resume_run) if resume_run else run_root / summary["run"]
    settings = ExperimentSettings(**summary["settings"])
    parameter_count = sum(parameter.numel() for parameter in build_scale_hyperprior(settings).parameters())
    for name, value in {
        "run_dir": str(run_dir.resolve()), "best_epoch": summary["best_epoch"],
        "best_validation_loss": summary["best_validation_loss"], "tail_validation": tail,
        "screen_epochs": epochs, "score_method": SCREEN_SCORE_METHOD,
        "parameter_count": parameter_count, "wall_time_s": summary["wall_time_s"],
        "best_checkpoint": str((run_dir / "checkpoints" / "best.pt").resolve()),
    }.items():
        trial.set_user_attr(name, value)
    return score


def run_screen(study: optuna.Study, *, config_path: Path) -> None:
    """Finish the enrolled grid without sampling or replacing any failed pair."""
    trials = _grid_trials(study)
    if set(trials) != set(SCREEN_GRID):
        raise ValueError("The study is missing screening grid pairs")
    states = optuna.trial.TrialState
    running = [trial for trial in trials.values() if trial.state == states.RUNNING]
    if len(running) > 1:
        raise RuntimeError("Study contains multiple interrupted trials; cannot safely select one")
    waiting = sorted((trial for trial in trials.values() if trial.state == states.WAITING),
                     key=lambda trial: trial.number)
    for saved in running + waiting:
        recovering = saved.state == states.RUNNING
        if recovering:
            trial = optuna.trial.Trial(study, saved._trial_id)
            print(f"Resuming interrupted trial {trial.number}", flush=True)
        else:
            trial = study.ask()
            if trial.number != saved.number:
                raise RuntimeError("Optuna returned a trial outside the expected screening queue")
            print(f"Starting trial {trial.number}", flush=True)
        try:
            prior_failure = trial.user_attrs.get("numerical_failure")
            if prior_failure is not None:
                raise NumericalFailure(**prior_failure)
            value = _objective(trial, config_path=config_path, recovering=recovering)
        except NumericalFailure as error:
            trial.set_user_attr("numerical_failure", error.details)
            study.tell(trial, state=states.FAIL)
            print(f"Trial {trial.number} failed: {error}", flush=True)
        else:
            study.tell(trial, value)
        complete, failed = screen_progress(study)
        print(f"Screening {complete + failed}/{len(SCREEN_GRID)}: {complete} complete, {failed} failed", flush=True)


def ranked_trials(study: optuna.Study) -> list[optuna.trial.FrozenTrial]:
    """Rank healthy, completed trials scored under the current study recipe."""
    spec = study.user_attrs.get("screen_spec", {})
    if spec.get("score_method") != SCREEN_SCORE_METHOD or spec.get("score_window") != SCREEN_SCORE_WINDOW:
        return []
    epochs = spec["settings"]["max_epochs"]
    trials = [trial for trial in study.trials
              if trial.state == optuna.trial.TrialState.COMPLETE
              and trial.value is not None and math.isfinite(trial.value)
              and "numerical_failure" not in trial.user_attrs
              and trial.user_attrs.get("score_method") == SCREEN_SCORE_METHOD
              and trial.user_attrs.get("screen_epochs") == epochs
              and {"run_dir", "best_checkpoint", "parameter_count"} <= trial.user_attrs.keys()]
    return sorted(trials, key=lambda trial: (trial.value, trial.user_attrs["parameter_count"], trial.number))


def select_finalists(study: optuna.Study) -> list[optuna.trial.FrozenTrial]:
    """Select the best completed trials with two distinct width pairs."""
    selected, widths = [], set()
    for trial in ranked_trials(study):
        pair = (trial.params["num_channels"], trial.params["latent_channels"])
        if pair not in widths:
            selected.append(trial)
            widths.add(pair)
        if len(selected) == 2:
            break
    if len(selected) != 2:
        raise ValueError("Two eligible completed trials with distinct widths are required")
    for trial in selected:
        latest = Path(trial.user_attrs["run_dir"]) / "checkpoints" / "latest.pt"
        best = Path(trial.user_attrs["best_checkpoint"])
        for path in (latest, best):
            if not path.is_file():
                raise ValueError(f"Finalist trial {trial.number} is missing checkpoint: {path}")
    return selected