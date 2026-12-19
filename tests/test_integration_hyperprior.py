"""A -> B contract: DIV2KDataset batches drive ScaleHyperprior training and validation."""

import dataclasses
import logging
import math
import random
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data.dataset import DIV2KDataset  # noqa: E402

pytest.importorskip("compressai")
from models.hyperprior import build_scale_hyperprior  # noqa: E402
from settings import ExperimentSettings  # noqa: E402
from codec.inference import (  # noqa: E402
    decode_image, encode_image, export_codec_checkpoint, image_metrics, load_codec,
)
from training.checkpoint import (  # noqa: E402
    load_checkpoint,
    restore_checkpoint,
    save_checkpoint,
)
from training.engine import (  # noqa: E402
    _check_gradients,
    build_training_components,
    train,
    train_one_step,
    validate,
)


@pytest.fixture
def settings():
    return ExperimentSettings(
        num_channels=32,
        latent_channels=48,
        lmbda=0.0067,
        learning_rate=1e-4,
        aux_learning_rate=1e-3,
        crop_size=256,
        seed=0,
        batch_size=2,
        max_steps=2,
        max_epochs=None,
    )


@pytest.fixture
def batch(tmp_path, settings):
    random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    for i in range(4):
        pixels = torch.randint(0, 256, (300, 400, 3), dtype=torch.uint8).numpy()
        Image.fromarray(pixels).save(tmp_path / f"{i:04d}.png")
    loader = DataLoader(
        DIV2KDataset(tmp_path, crop_size=settings.crop_size),
        batch_size=settings.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(settings.seed),
    )
    return next(iter(loader))


@pytest.fixture
def model(settings):
    # Small N/M keeps the test fast; the architecture is the same as the notebook's model.
    return build_scale_hyperprior(settings=settings)


def test_one_training_step(batch, model, settings):
    """Objective: settings reach the model, optimizers and loss, and one step trains the model.

    Steps:
      1. Build the model and training components from `settings` (N=32, M=48).
      2. Check widths, both learning rates, lambda and the batch shape.
      3. Run `train_one_step` on one DIV2KDataset batch.

    Expected: the reconstruction has the batch's shape; loss, bpp_loss, mse_loss and aux_loss are
    finite; the first encoder weight changed.
    """
    assert model.N == 32
    assert model.M == 48
    optimizer, aux_optimizer, criterion = build_training_components(model, settings)
    assert optimizer.param_groups[0]["lr"] == settings.learning_rate
    assert aux_optimizer.param_groups[0]["lr"] == settings.aux_learning_rate
    assert criterion.lmbda == settings.lmbda
    assert batch.shape == (settings.batch_size, 3, settings.crop_size, settings.crop_size)

    weight_before = model.g_a[0].weight.detach().clone()
    result = train_one_step(model, batch, optimizer, aux_optimizer, criterion)

    assert result["x_hat"].shape == batch.shape
    assert all(torch.isfinite(result[key]) for key in ("loss", "bpp_loss", "mse_loss", "aux_loss"))
    assert not torch.equal(model.g_a[0].weight, weight_before)


def test_gradient_guard_clips_only_the_supplied_optimizer():
    first = torch.nn.Parameter(torch.zeros(1))
    second = torch.nn.Parameter(torch.zeros(1))
    quantiles = torch.nn.Parameter(torch.zeros(1))
    first.grad, second.grad, quantiles.grad = torch.tensor([3.0]), torch.tensor([4.0]), torch.tensor([12.0])
    main = torch.optim.Adam([{"params": [first]}, {"params": [second]}])
    auxiliary = torch.optim.Adam([quantiles])

    assert _check_gradients(main, "main").item() == 5.0
    assert _check_gradients(main, "main", 1.0).item() == 5.0
    torch.testing.assert_close(first.grad, torch.tensor([0.6]))
    torch.testing.assert_close(second.grad, torch.tensor([0.8]))
    assert _check_gradients(auxiliary, "auxiliary").item() == 12.0
    assert quantiles.grad.item() == 12.0


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_gradient_guard_rejects_nonfinite_norm(value):
    parameter = torch.nn.Parameter(torch.zeros(1))
    parameter.grad = torch.tensor([value])
    with pytest.raises(FloatingPointError, match="Non-finite main gradient norm"):
        _check_gradients(torch.optim.Adam([parameter]), "main", 1.0)


@pytest.mark.parametrize("name", ["main", "auxiliary"])
def test_invalid_gradient_blocks_affected_optimizer(batch, model, settings, name):
    optimizer, aux_optimizer, criterion = build_training_components(model, settings)
    affected = optimizer if name == "main" else aux_optimizer
    parameter = affected.param_groups[0]["params"][0]
    before = parameter.detach().clone()
    parameter.register_hook(lambda gradient: torch.full_like(gradient, float("nan")))

    with pytest.raises(FloatingPointError, match=f"Non-finite {name} gradient norm"):
        train_one_step(model, batch, optimizer, aux_optimizer, criterion, max_grad_norm=1.0)
    assert not affected.state
    assert torch.equal(parameter, before)


def test_compress_decompress_roundtrip(batch, model):
    """Objective: an untrained model can encode a batch to real bitstreams and decode it.

    Steps:
      1. Switch to eval mode and `update(force=True)` to build the entropy-coder tables.
      2. Compress the batch, then decompress the strings with the returned shape.

    compressed image is a dictionary containing the byte strings and the shape of the batch.
    example:
        {
            "strings": [[b"...", b"...", ...]],  # one list of byte strings per image in the batch
            "shape": (batch_size, 3, crop_size, crop_size)
        }
    
    Expected: the decoded batch has the input's shape and every image has a nonempty byte stream.
    This checks the codec path works, not reconstruction quality.
    """
    model.eval()
    model.update(force=True)
    with torch.no_grad():
        compressed = model.compress(batch)
        x_hat = model.decompress(compressed["strings"], compressed["shape"])["x_hat"]
    assert x_hat.shape == batch.shape
    assert all(len(s) > 0 for s in compressed["strings"][0]) # Ensure every image in the batch has a nonempty byte stream


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_channels": 0},
        {"latent_channels": 0},
        {"lmbda": 0},
        {"learning_rate": float("inf")},
        {"aux_learning_rate": -1},
        {"max_grad_norm": 0},
        {"max_grad_norm": -1},
        {"max_grad_norm": True},
        {"max_grad_norm": "1.0"},
        {"max_grad_norm": float("nan")},
        {"max_grad_norm": float("inf")},
        {"crop_size": 0},
        {"seed": -1},
        {"batch_size": 0},
        {"max_steps": 0},
        {"max_steps": None, "max_epochs": None},
        {"num_workers": -1},
        {"device": "tpu"},
    ],
)
def test_invalid_experiment_settings_are_rejected(overrides):
    """Objective: invalid experiment settings fail early with a clear error.

    Steps: construct `ExperimentSettings` with one bad value per case (non-positive widths, lambda,
    crop or batch size; non-finite or negative learning rate; negative seed; zero max_steps; no
    step and no epoch limit; negative num_workers; unsupported device).

    Expected: every case raises `ValueError`.
    """
    with pytest.raises(ValueError):
        ExperimentSettings(**overrides)


def test_model_widths_must_match_training_settings(model):
    """Objective: training components cannot be built for a model that disagrees with the settings.

    Steps: take the N=32, M=48 model and request components from settings with N=16, M=24.

    Expected: `ValueError` mentioning that the channel counts do not match.
    """
    settings = ExperimentSettings(num_channels=16, latent_channels=24)
    with pytest.raises(ValueError, match="do not match"):
        build_training_components(model, settings)


def test_model_factory_uses_custom_widths():
    """Objective: non-default widths in the settings are what the model is built with.

    Steps: build a model from settings with N=16 and M=24.

    Expected: `model.N == 16` and `model.M == 24`.
    """
    settings = ExperimentSettings(num_channels=16, latent_channels=24)
    model = build_scale_hyperprior(settings=settings)
    assert model.N == settings.num_channels
    assert model.M == settings.latent_channels


def test_codec_checkpoint_roundtrip_with_odd_dimensions(image_dirs, tiny_settings, tmp_path):
    settings = dataclasses.replace(tiny_settings, max_steps=1)
    checkpoint = tmp_path / "run.pt"
    train(settings, *image_dirs, checkpoint_path=checkpoint)
    checkpoint_before = checkpoint.read_bytes()
    model, loaded_settings = load_codec(checkpoint)
    image = Image.new("RGB", (77, 65), (120, 80, 200))

    bitstream = encode_image(model, image)
    reconstruction = decode_image(model, bitstream)
    metrics = image_metrics(image, reconstruction, bitstream)

    assert loaded_settings == settings
    assert checkpoint.read_bytes() == checkpoint_before
    assert reconstruction.size == image.size
    assert metrics["bytes"] == len(bitstream)
    assert metrics["bpp"] == pytest.approx(8 * len(bitstream) / (77 * 65))
    assert math.isfinite(metrics["psnr_db"])
    codec_path = tmp_path / "codec.pt"
    export_codec_checkpoint(model, loaded_settings, codec_path)
    reloaded, reloaded_settings = load_codec(codec_path)
    assert reloaded_settings == settings
    assert decode_image(reloaded, bitstream).tobytes() == reconstruction.tobytes()
    with pytest.raises(FileExistsError):
        export_codec_checkpoint(model, loaded_settings, codec_path)
    with pytest.raises(ValueError, match="Invalid or truncated"):
        decode_image(model, bitstream[:-1])


def test_codec_metrics_use_rgb_pixels_and_complete_bytes():
    original = Image.new("RGB", (2, 2), (0, 0, 0))
    reconstruction = Image.new("RGB", (2, 2), (10, 20, 30))
    metrics = image_metrics(original, reconstruction, b"12345")

    assert metrics["bytes"] == 5
    assert metrics["bpp"] == 10
    assert metrics["psnr_db"] == pytest.approx(10 * math.log10(255 ** 2 / ((100 + 400 + 900) / 3)))
    assert math.isinf(image_metrics(original, original, b"12345")["psnr_db"])


def write_noise_images(folder, count):
    folder.mkdir()
    for i in range(count):
        pixels = torch.randint(0, 256, (80, 96, 3), dtype=torch.uint8).numpy()
        Image.fromarray(pixels).save(folder / f"{i:04d}.png")
    return folder


@pytest.fixture
def image_dirs(tmp_path):
    torch.manual_seed(0)
    return write_noise_images(tmp_path / "train", 4), write_noise_images(tmp_path / "valid", 3)


@pytest.fixture
def tiny_settings():
    # Tiny widths keep full runs fast; this model needs crop sizes that are multiples of 64.
    return ExperimentSettings(
        num_channels=8, latent_channels=8, crop_size=64, batch_size=2, max_steps=3, max_epochs=None
    )


@pytest.mark.parametrize(
    ("max_steps", "max_epochs", "validated_steps"),
    [
        (3, None, [2, 3]),
        (None, 2, [2, 4]), 
        (5, 1, [2])],
)
def test_tiny_training_run_stops_at_limit(
    image_dirs, tiny_settings, caplog, max_steps, max_epochs, validated_steps
):
    """Objective: `train` stops at the step or epoch limit and validates after each epoch.

    Steps: run `train` on 4 training and 3 validation images (batch size 2, so 2 steps per epoch)
    with logging every step, for three limits: max_steps=3; max_epochs=2; max_steps=5 with
    max_epochs=1.

    Expected: validation records at steps [2, 3], [2, 4] and [2] respectively (the earlier limit
    wins); all recorded values are finite; the log contains the settings, estimated bpp and
    validation loss.
    """
    caplog.set_level(logging.INFO, logger="training.engine") # Capture INFO logs from the training engine
    settings = dataclasses.replace(tiny_settings, max_steps=max_steps, max_epochs=max_epochs) # Update tiny_settings with the current test's max_steps and max_epochs

    _, history = train(settings, *image_dirs, log_interval=1) 

    assert [record["step"] for record in history] == validated_steps
    assert all(math.isfinite(value) for record in history for value in record.values())
    assert f"Settings: {settings}" in caplog.text
    assert "est_bpp=" in caplog.text
    assert "val_loss=" in caplog.text
    assert all(record["train_clip_fraction"] == 0.0 for record in history)
    for field in ("main_grad_norm=", "aux_grad_norm=", "x_hat=[", "lr=0.0001", "aux_lr=0.001"):
        assert field in caplog.text


def test_fixed_seed_reproduces_training(image_dirs, tiny_settings):
    """Objective: the same seed gives the same initialization, data order, crops and training.

    Steps: run `train` twice with identical settings and data, then compare the histories
    (ignoring elapsed and step times) and every model tensor.

    Expected: histories are equal and all weights are bitwise identical (CPU run).
    """
    first_model, first_history = train(tiny_settings, *image_dirs)
    second_model, second_history = train(tiny_settings, *image_dirs)

    for record in first_history + second_history:
        del record["elapsed_s"], record["train_step_s"]
    assert first_history == second_history
    second_state = second_model.state_dict()
    assert all(
        torch.equal(value, second_state[name])
        for name, value in first_model.state_dict().items()
    )


def test_validation_is_deterministic_and_read_only(image_dirs, tiny_settings):
    """Objective: validation measures the model without changing it.

    Steps:
      1. Build a fresh model and a validation loader of fixed center crops without flips.
      2. Copy the model state, then call `validate` twice.

    Expected: both calls return identical metrics; the model is back in training mode; every
    weight and buffer equals the copy; no parameter has a gradient.
    """
    model = build_scale_hyperprior(settings=tiny_settings)
    _, _, criterion = build_training_components(model, tiny_settings)
    dataset = DIV2KDataset(
        image_dirs[1],
        crop_size=tiny_settings.crop_size,
        horizontal_flip=False,
        vertical_flip=False,
        random_crop=False,
    )
    loader = DataLoader(dataset, batch_size=tiny_settings.batch_size)
    state_before = {name: value.clone() for name, value in model.state_dict().items()}

    metrics = validate(model, loader, criterion)

    assert validate(model, loader, criterion) == metrics
    assert model.training
    assert all(torch.equal(state_before[name], value) for name, value in model.state_dict().items())
    assert all(parameter.grad is None for parameter in model.parameters())


def test_train_rejects_invalid_run_arguments(tmp_path):
    """Objective: `train` refuses to run with a leaky data split or a bad logging interval.

    Steps: call `train` (a) with the training folder equal to the validation folder's parent and
    (b) with `log_interval=0`.

    Expected: (a) `ValueError` mentioning overlap; (b) `ValueError` mentioning log_interval. Both
    are raised before any data is read or model is built.
    """
    with pytest.raises(ValueError, match="overlap"):
        train(ExperimentSettings(), tmp_path, tmp_path / "valid")
    with pytest.raises(ValueError, match="log_interval"):
        train(ExperimentSettings(), tmp_path / "train", tmp_path / "valid", log_interval=0)


def test_parallel_workers_reproduce_training(image_dirs, tiny_settings):
    """Objective: loading data with worker processes keeps a fixed seed reproducible.

    Steps: run `train` twice with `num_workers=2` and identical settings and data.

    Expected: histories (ignoring elapsed time) and all weights are identical. Crops differ from
    a `num_workers=0` run, so compare runs only at the same worker count.
    """
    settings = dataclasses.replace(tiny_settings, num_workers=2)
    first_model, first_history = train(settings, *image_dirs)
    second_model, second_history = train(settings, *image_dirs)

    for record in first_history + second_history:
        del record["elapsed_s"], record["train_step_s"]
    assert first_history == second_history
    second_state = second_model.state_dict()
    assert all(
        torch.equal(value, second_state[name])
        for name, value in first_model.state_dict().items()
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_training_runs_on_gpu(image_dirs, tiny_settings):
    """Objective: `device="cuda"` trains and validates on the GPU.

    Steps: run `train` with `device="cuda"` and `num_workers=2`.

    Expected: the returned model's parameters are on CUDA and all recorded values are finite.
    GPU results are not compared bitwise with CPU results.
    """
    settings = dataclasses.replace(tiny_settings, device="cuda", num_workers=2)

    model, history = train(settings, *image_dirs)

    assert next(model.parameters()).device.type == "cuda"
    assert all(math.isfinite(value) for record in history for value in record.values())


def test_cuda_request_without_cuda_fails_clearly(image_dirs, tiny_settings, monkeypatch):
    """Objective: asking for a GPU on a machine without one fails before any work starts.

    Steps: pretend CUDA is unavailable and call `train` with `device="cuda"`.

    Expected: `RuntimeError` saying CUDA is not available.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    settings = dataclasses.replace(tiny_settings, device="cuda")
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        train(settings, *image_dirs)


def assert_same_state(first, second):
    if isinstance(first, torch.Tensor):
        assert torch.equal(first, second)
    elif isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            assert_same_state(first[key], second[key])
    elif isinstance(first, (list, tuple)):
        assert len(first) == len(second)
        for first_item, second_item in zip(first, second):
            assert_same_state(first_item, second_item)
    else:
        assert first == second


def test_checkpoint_roundtrip_restores_training_state(image_dirs, tiny_settings, tmp_path):
    """Objective: a saved checkpoint restores model, both optimizers, counters and RNG states.

    Steps:
      1. Take two training steps so the Adam optimizers hold state, then save a checkpoint.
      2. Draw one random number from Python and one from PyTorch.
      3. Build a differently initialized model and optimizers, disturb the RNGs, and restore.

    Expected: restore returns (epoch, step, history); model weights, optimizer states and the
    shuffle generator equal the saved ones; the next Python and PyTorch draws match step 2.
    """

    def build(seed):
        torch.manual_seed(seed)
        model = build_scale_hyperprior(settings=tiny_settings)
        return model, *build_training_components(model, tiny_settings)

    model, optimizer, aux_optimizer, criterion = build(1)
    generator = torch.Generator().manual_seed(5)
    batch = next(iter(DataLoader(DIV2KDataset(image_dirs[0], crop_size=64), batch_size=2)))
    for _ in range(2):
        train_one_step(model, batch, optimizer, aux_optimizer, criterion)
    history = [{"epoch": 1, "step": 2, "elapsed_s": 0.5}]
    path = tmp_path / "run.pt"
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        aux_optimizer=aux_optimizer,
        settings=tiny_settings,
        epoch=1,
        step=2,
        history=history,
        train_generator=generator,
        provenance=None,
    )
    expected_python, expected_torch = random.random(), torch.rand(1)

    restored, restored_optimizer, restored_aux_optimizer, _ = build(2)
    restored_generator = torch.Generator().manual_seed(99)
    random.seed(7)
    torch.manual_seed(7)
    legacy = load_checkpoint(path)
    del legacy["settings"]["max_grad_norm"]
    result = restore_checkpoint(
        legacy,
        model=restored,
        optimizer=restored_optimizer,
        aux_optimizer=restored_aux_optimizer,
        settings=tiny_settings,
        train_generator=restored_generator,
    )

    assert result == (1, 2, history)
    assert_same_state(model.state_dict(), restored.state_dict())
    assert_same_state(optimizer.state_dict(), restored_optimizer.state_dict())
    assert_same_state(aux_optimizer.state_dict(), restored_aux_optimizer.state_dict())
    assert torch.equal(generator.get_state(), restored_generator.get_state())
    assert random.random() == expected_python
    assert torch.equal(torch.rand(1), expected_torch)


@pytest.mark.parametrize("max_grad_norm", [None, 1.0])
def test_resumed_run_matches_uninterrupted_run(image_dirs, tiny_settings, tmp_path, max_grad_norm):
    """Objective: stopping after an epoch and resuming gives the same result as not stopping.

    Steps: train 2 epochs in one run; separately train 1 epoch with `checkpoint_path`, then
    resume from that file with the 2-epoch limit.

    Expected: identical per-epoch history (ignoring elapsed time) and bitwise-identical weights
    (CPU, `num_workers=0`). This only holds if the optimizer and RNG states were restored too.
    """
    full = dataclasses.replace(tiny_settings, max_steps=None, max_epochs=2, max_grad_norm=max_grad_norm)
    full_model, full_history = train(full, *image_dirs)
    if max_grad_norm is not None:
        assert any(record["train_clip_fraction"] > 0 for record in full_history)
    checkpoint = tmp_path / "run.pt"
    train(dataclasses.replace(full, max_epochs=1), *image_dirs, checkpoint_path=checkpoint)

    resumed_model, resumed_history = train(full, *image_dirs, resume_from=checkpoint)

    for record in full_history + resumed_history:
        del record["elapsed_s"], record["train_step_s"]
    assert resumed_history == full_history
    assert_same_state(full_model.state_dict(), resumed_model.state_dict())


def test_resume_rejects_changed_experiment_settings(image_dirs, tiny_settings, tmp_path):
    """Objective: a checkpoint cannot continue under a different experiment.

    Steps: save a checkpoint, then resume with a different `lmbda`.

    Expected: `ValueError` naming `lmbda`. Limits, workers and device may change.
    """
    checkpoint = tmp_path / "run.pt"
    train(tiny_settings, *image_dirs, checkpoint_path=checkpoint)

    with pytest.raises(ValueError, match="lmbda"):
        train(
            dataclasses.replace(tiny_settings, lmbda=0.01), *image_dirs, resume_from=checkpoint
        )
    with pytest.raises(ValueError, match="max_grad_norm"):
        train(dataclasses.replace(tiny_settings, max_grad_norm=1.0), *image_dirs, resume_from=checkpoint)


def test_resume_after_finished_budget_trains_no_further(image_dirs, tiny_settings, tmp_path):
    """Objective: resuming a run whose step limit is already reached does no extra training.

    Steps: train to `max_steps=3` (stopping mid-epoch) with a checkpoint, then resume with the
    same settings.

    Expected: the returned history and weights equal the checkpoint's.
    """
    checkpoint = tmp_path / "run.pt"
    train(tiny_settings, *image_dirs, checkpoint_path=checkpoint)
    saved = load_checkpoint(checkpoint)

    model, history = train(tiny_settings, *image_dirs, resume_from=checkpoint)

    assert saved["step"] == 3
    assert history == saved["history"]
    assert_same_state(model.state_dict(), saved["model"])


def test_checkpoint_records_settings_and_provenance(image_dirs, tiny_settings, tmp_path):
    """Objective: a checkpoint identifies the run that produced it.

    Steps: train one epoch with `checkpoint_path` and load the file.

    Expected: it holds the resolved settings, epoch 1 at step 2, software versions, a data
    fingerprint (image count and SHA-256) for each folder, and no leftover temporary file.
    """
    settings = dataclasses.replace(tiny_settings, max_steps=None, max_epochs=1)
    path = tmp_path / "run.pt"
    train(settings, *image_dirs, checkpoint_path=path)

    checkpoint = load_checkpoint(path)

    assert checkpoint["settings"] == dataclasses.asdict(settings)
    assert (checkpoint["epoch"], checkpoint["step"]) == (1, 2)
    provenance = checkpoint["provenance"]
    assert provenance["torch"] == torch.__version__
    assert "git" in provenance
    assert provenance["train_data"]["image_count"] == 4
    assert provenance["valid_data"]["image_count"] == 3
    assert len(provenance["train_data"]["sha256"]) == 64
    assert provenance["train_data"] != provenance["valid_data"]
    assert not path.with_name("run.pt.tmp").exists()
