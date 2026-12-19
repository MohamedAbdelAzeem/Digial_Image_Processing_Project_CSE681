"""Reusable training and validation operations for learned image compression."""

import itertools
import logging
import math
import random
import time
from pathlib import Path

import compressai
import torch
from compressai.losses import RateDistortionLoss
from compressai.models import ScaleHyperprior
from torch import Tensor
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from data.dataset import DIV2KDataset
from data.paths import DIV2K_DIR, DIV2K_VALID_DIR
from models.hyperprior import build_scale_hyperprior
from settings import ExperimentSettings, validate_positive_number
from training.checkpoint import (
    check_resume_checkpoint,
    collect_provenance,
    load_checkpoint,
    restore_checkpoint,
    save_checkpoint,
)
from training.stability import NumericalFailure, ValidationHealth

logger = logging.getLogger(__name__)

TRAIN_METRICS = ("loss", "bpp_loss", "mse_loss", "aux_loss", "main_grad_norm", "aux_grad_norm")

# Training component builder: creates optimizers and rate-distortion criterion based on model and settings.
def build_training_components(
    model: ScaleHyperprior,
    settings: ExperimentSettings,
) -> tuple[Optimizer, Optimizer, RateDistortionLoss]:
    """Create the main/auxiliary optimizers and rate-distortion criterion."""
    if model.N != settings.num_channels or model.M != settings.latent_channels:
        raise ValueError("Model channel counts do not match experiment settings")

    main_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.endswith(".quantiles")
    ]
    aux_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if name.endswith(".quantiles")
    ]
    if not main_parameters or not aux_parameters:
        raise ValueError("Model must provide main parameters and entropy quantiles")

    optimizer = torch.optim.Adam(main_parameters, lr=settings.learning_rate)
    aux_optimizer = torch.optim.Adam(aux_parameters, lr=settings.aux_learning_rate)
    criterion = RateDistortionLoss(lmbda=settings.lmbda)
    return optimizer, aux_optimizer, criterion


def _check_gradients(optimizer: Optimizer, name: str, max_norm: float | None = None) -> Tensor:
    """Check this optimizer's gradients and return their L2 norm before any clipping."""
    parameters = [
        parameter for group in optimizer.param_groups for parameter in group["params"]
        if parameter.grad is not None
    ]
    norm = torch.nn.utils.get_total_norm([parameter.grad for parameter in parameters])
    if not torch.isfinite(norm):
        raise FloatingPointError(f"Non-finite {name} gradient norm: {norm.item()}")
    if max_norm is not None and norm.item() > max_norm:
        torch.nn.utils.clip_grads_with_norm_(parameters, max_norm, norm)
    return norm


def train_one_step(
    model: ScaleHyperprior,
    batch: Tensor,
    optimizer: Optimizer,
    aux_optimizer: Optimizer,
    criterion: RateDistortionLoss,
    *,
    max_grad_norm: float | None = None,
) -> dict[str, Tensor]:
    """Apply both updates, optionally limiting only the rate-distortion gradient norm."""
    if max_grad_norm is not None:
        validate_positive_number("max_grad_norm", max_grad_norm)

    batch = batch.to(next(model.parameters()).device, non_blocking=True)
    model.train() # Set model to training mode for the main and auxiliary updates
    optimizer.zero_grad(set_to_none=True) # Reset gradients for main optimizer
    aux_optimizer.zero_grad(set_to_none=True) # Reset gradients for auxiliary optimizer

    output = model(batch) # Forward pass through the model
    losses = criterion(output, batch) # Compute rate-distortion loss

    # Check for non-finite main loss before backpropagation
    for metric, value in losses.items():
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"Non-finite training metric: {metric}")
    
    losses["loss"].backward() # Backpropagate main loss
    main_grad_norm = _check_gradients(optimizer, "main", max_grad_norm)
    optimizer.step() # Update main parameters

    aux_optimizer.zero_grad(set_to_none=True) # Reset gradients for auxiliary optimizer before computing aux loss
    aux_loss = model.aux_loss() # Compute auxiliary loss
    if not torch.isfinite(aux_loss).all():
        raise FloatingPointError("Non-finite auxiliary loss")
    
    aux_loss.backward() # Backpropagate auxiliary loss
    aux_grad_norm = _check_gradients(aux_optimizer, "auxiliary")
    aux_optimizer.step() # Update auxiliary parameters

    result = {name: value.detach() for name, value in losses.items()}
    result["aux_loss"] = aux_loss.detach()
    result["main_grad_norm"] = main_grad_norm
    result["aux_grad_norm"] = aux_grad_norm
    result["x_hat"] = output["x_hat"].detach()
    return result


def validate(
    model: ScaleHyperprior,
    loader: DataLoader,
    criterion: RateDistortionLoss,
) -> dict[str, float]:
    """Average rate-distortion metrics over `loader` without updating the model."""
    was_training = model.training
    # Eval mode rounds latents instead of adding noise, so repeated validation matches.
    model.eval()
    totals = {"loss": 0.0, "bpp_loss": 0.0, "mse_loss": 0.0}
    image_count = 0
    device = next(model.parameters()).device
    try:
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device, non_blocking=True)
                losses = criterion(model(batch), batch)
                for name in totals:
                    value = losses[name].item()
                    if not math.isfinite(value):
                        raise FloatingPointError(f"Non-finite validation metric: {name}={value}")
                    totals[name] += value * len(batch)
                image_count += len(batch)
    finally:
        model.train(was_training)
    return {name: total / image_count for name, total in totals.items()}


def train(
    settings: ExperimentSettings,
    train_dir: str | Path = DIV2K_DIR,
    valid_dir: str | Path = DIV2K_VALID_DIR,
    *,
    log_interval: int = 10,
    checkpoint_path: str | Path | None = None,
    best_checkpoint_path: str | Path | None = None,
    resume_from: str | Path | None = None,
    epoch_callback=None,
) -> tuple[ScaleHyperprior, list[dict[str, float]]]:
    """Train from scratch until a step or epoch limit, validating after each epoch.

    `checkpoint_path` receives the latest state after every epoch. `best_checkpoint_path`
    receives the full state when validation loss improves. `resume_from` continues from the
    latest checkpoint; limits count from the start of the whole run. Exact resume is limited to
    CPU with `num_workers=0`.
    """
    train_dir = Path(train_dir).resolve()
    valid_dir = Path(valid_dir).resolve()
    if train_dir.is_relative_to(valid_dir) or valid_dir.is_relative_to(train_dir):
        raise ValueError("Training and validation directories must not overlap")
    if log_interval <= 0:
        raise ValueError("log_interval must be a positive integer")
    if checkpoint_path is not None and best_checkpoint_path is not None:
        if Path(checkpoint_path).resolve() == Path(best_checkpoint_path).resolve():
            raise ValueError("Latest and best checkpoint paths must be different")
    device = torch.device(settings.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("settings.device is 'cuda' but CUDA is not available")

    # Does nothing if the caller has already configured logging.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # torch drives initialization and quantization noise; random drives crops and flips.
    random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    # Initialize on the CPU so the starting weights match across devices, then move.
    model = build_scale_hyperprior(settings=settings).to(device)
    optimizer, aux_optimizer, criterion = build_training_components(model, settings)
    # Workers and pinned memory feed the GPU; persistent workers avoid a respawn every epoch.
    loader_options = {
        "batch_size": settings.batch_size,
        "num_workers": settings.num_workers, # Number of DataLoader worker processes; 0 means in-process loading.
        "persistent_workers": settings.num_workers > 0, # Keep worker processes alive across epochs if using multiple workers.
        "pin_memory": device.type == "cuda", # Copy tensors into pinned memory before transferring to CUDA for faster host-to-device transfer.  
    }
    train_generator = torch.Generator().manual_seed(settings.seed)
    train_loader = DataLoader(
        DIV2KDataset(train_dir, crop_size=settings.crop_size),
        shuffle=True,
        # Its own generator keeps data order unchanged when only model widths change.
        generator=train_generator,
        **loader_options,
    )
    valid_loader = DataLoader(
        DIV2KDataset(
            valid_dir,
            crop_size=settings.crop_size,
            horizontal_flip=False,
            vertical_flip=False,
            random_crop=False,
        ),
        # A private generator stops validation passes from advancing the global PyTorch RNG.
        generator=torch.Generator(),
        **loader_options,
    )

    logger.info("Settings: %s", settings)
    logger.info(
        "Data: %d training images in %s; %d validation images in %s",
        len(train_loader.dataset),
        train_dir,
        len(valid_loader.dataset),
        valid_dir,
    )
    logger.info("Software: torch %s, compressai %s", torch.__version__, compressai.__version__)
    if device.type == "cuda":
        logger.info("Device: %s", torch.cuda.get_device_name(device))

    last_epoch, step, history = 0, 0, []
    health = ValidationHealth()
    best_validation_loss, best_epoch = float("inf"), 0
    best_checkpoint_path = Path(best_checkpoint_path) if best_checkpoint_path is not None else None
    if resume_from is not None:
        resume_checkpoint = load_checkpoint(resume_from)
        health = check_resume_checkpoint(resume_checkpoint, settings)
        last_epoch, step, history = restore_checkpoint(
            resume_checkpoint,
            model=model,
            optimizer=optimizer,
            aux_optimizer=aux_optimizer,
            settings=settings,
            train_generator=train_generator,
        )
        best_validation_loss = resume_checkpoint.get("best_validation_loss")
        best_epoch = resume_checkpoint.get("best_epoch")
        if best_validation_loss is None or best_epoch is None:
            if best_checkpoint_path is not None and best_checkpoint_path.is_file():
                previous_best = load_checkpoint(best_checkpoint_path)
                best_validation_loss = previous_best.get(
                    "best_validation_loss", previous_best["history"][-1]["val_loss"]
                )
                best_epoch = previous_best.get("best_epoch", previous_best["epoch"])
            elif history:
                previous_best = min(history, key=lambda record: record["val_loss"])
                best_validation_loss = previous_best["val_loss"]
                best_epoch = previous_best["epoch"]
            else:
                best_validation_loss, best_epoch = float("inf"), 0

        if (
            best_checkpoint_path is not None
            and not best_checkpoint_path.is_file()
            and best_epoch == last_epoch
        ):
            save_checkpoint(
                best_checkpoint_path,
                model=model,
                optimizer=optimizer,
                aux_optimizer=aux_optimizer,
                settings=settings,
                epoch=last_epoch,
                step=step,
                history=history,
                train_generator=train_generator,
                provenance=resume_checkpoint.get("provenance"),
                best_validation_loss=best_validation_loss,
                best_epoch=best_epoch,
            )
        elif (
            best_checkpoint_path is not None
            and not best_checkpoint_path.is_file()
            and best_epoch < last_epoch
        ):
            logger.warning(
                "Best checkpoint for epoch %d is unavailable; legacy latest checkpoint is from epoch %d",
                best_epoch,
                last_epoch,
            )
        logger.info("Resumed from %s after epoch %d, step %d", resume_from, last_epoch, step)
        if settings.max_steps is not None and step >= settings.max_steps:
            return model, history
    provenance = (
        collect_provenance(train_dir, valid_dir) if checkpoint_path is not None else None
    )

    if settings.max_epochs is None:
        epochs = itertools.count(last_epoch + 1)
    else:
        epochs = range(last_epoch + 1, settings.max_epochs + 1)

# ======================== Training Loop =========================
    # Elapsed time continues from the checkpointed run.
    start = time.perf_counter() - (history[-1]["elapsed_s"] if history else 0.0)
    for epoch in epochs:
        totals = dict.fromkeys(TRAIN_METRICS, 0.0)
        epoch_steps = 0
        clipped_steps = 0
        epoch_start = time.perf_counter()
        for batch in train_loader:
            try:
                result = train_one_step(
                    model, batch, optimizer, aux_optimizer, criterion, max_grad_norm=settings.max_grad_norm
                )
            except FloatingPointError as error:
                raise NumericalFailure(str(error), epoch=epoch, step=step + 1) from error
            step += 1
            epoch_steps += 1
            metrics = {name: result[name].item() for name in TRAIN_METRICS}
            if settings.max_grad_norm is not None and metrics["main_grad_norm"] > settings.max_grad_norm:
                clipped_steps += 1
            for name, value in metrics.items():
                totals[name] += value
            if step % log_interval == 0:
                raw_min, raw_max = torch.aminmax(result["x_hat"])
                logger.info(
                    "epoch %(epoch)d step %(step)d: loss=%(loss).4f est_bpp=%(bpp_loss).4f "
                    "mse=%(mse_loss).6f aux=%(aux_loss).2f elapsed=%(elapsed_s).1fs "
                    "main_grad_norm=%(main_grad_norm).4g aux_grad_norm=%(aux_grad_norm).4g "
                    "x_hat=[%(raw_min).4g,%(raw_max).4g] lr=%(lr).6g aux_lr=%(aux_lr).6g",
                    {
                        "epoch": epoch,
                        "step": step,
                        "elapsed_s": time.perf_counter() - start,
                        "raw_min": raw_min.item(),
                        "raw_max": raw_max.item(),
                        "lr": optimizer.param_groups[0]["lr"],
                        "aux_lr": aux_optimizer.param_groups[0]["lr"],
                        **metrics,
                    },
                )
            if step == settings.max_steps:
                break

        # Mean wall time per step, data loading included, validation excluded.
        record = {
            "epoch": epoch,
            "step": step,
            "train_step_s": (time.perf_counter() - epoch_start) / epoch_steps,
            "train_clip_fraction": clipped_steps / epoch_steps,
        }
        record.update({f"train_{name}": totals[name] / epoch_steps for name in TRAIN_METRICS})
        try:
            validation = validate(model, valid_loader, criterion)
        except FloatingPointError as error:
            raise NumericalFailure(str(error), epoch=epoch, step=step) from error
        record.update({f"val_{name}": value for name, value in validation.items()})
        record["elapsed_s"] = time.perf_counter() - start
        health.observe(record)
        history.append(record)
        improved = validation["loss"] < best_validation_loss
        if improved:
            best_validation_loss = validation["loss"]
            best_epoch = epoch
        logger.info(
            "epoch %(epoch)d done at step %(step)d: train_loss=%(train_loss).4f "
            "val_loss=%(val_loss).4f val_est_bpp=%(val_bpp_loss).4f val_mse=%(val_mse_loss).6f "
            "step_time=%(train_step_s).3fs elapsed=%(elapsed_s).1fs "
            "mean_main_grad_norm=%(train_main_grad_norm).4g mean_aux_grad_norm=%(train_aux_grad_norm).4g "
            "clip_fraction=%(train_clip_fraction).4f",
            record,
        )

        # Save a checkpoint after each epoch if a path is provided.
        if checkpoint_path is not None:
            save_checkpoint(
                checkpoint_path,
                model=model,
                optimizer=optimizer,
                aux_optimizer=aux_optimizer,
                settings=settings,
                epoch=epoch,
                step=step,
                history=history,
                train_generator=train_generator,
                provenance=provenance,
                best_validation_loss=best_validation_loss,
                best_epoch=best_epoch,
            )
        if improved and best_checkpoint_path is not None:
            save_checkpoint(
                best_checkpoint_path,
                model=model,
                optimizer=optimizer,
                aux_optimizer=aux_optimizer,
                settings=settings,
                epoch=epoch,
                step=step,
                history=history,
                train_generator=train_generator,
                provenance=provenance,
                best_validation_loss=best_validation_loss,
                best_epoch=best_epoch,
            )
            logger.info("Saved best checkpoint at epoch %d (validation loss %.6f)", epoch, best_validation_loss)
        if epoch_callback is not None:
            epoch_callback(record.copy())
        if step == settings.max_steps:
            break

    return model, history