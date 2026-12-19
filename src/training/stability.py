"""Numerical failure policy for a single training run."""

import math
from collections.abc import Mapping

POLICY_VERSION = 2
LOSS_SPIKE_RATIO = 100.0


class NumericalFailure(FloatingPointError):
    def __init__(self, reason: str, *, epoch: int, step: int, **details):
        super().__init__(f"Epoch {epoch}, step {step}: {reason}")
        self.details = {"policy_version": POLICY_VERSION, "reason": reason,
                        "epoch": epoch, "step": step, **details}


class ValidationHealth:
    def __init__(self) -> None:
        self.best: float | None = None

    def observe(self, record: Mapping[str, float]) -> None:
        """Reject nonfinite metrics or a loss spike before updating the best loss."""
        position = {"epoch": int(record["epoch"]), "step": int(record["step"])}
        for name, value in record.items():
            if name.startswith(("val_", "train_")) and not math.isfinite(value):
                raise NumericalFailure(f"Non-finite {name}", **position, metric=name, value=str(value))
        loss = record["val_loss"]
        if self.best is not None and loss / self.best > LOSS_SPIKE_RATIO:
            raise NumericalFailure(f"Validation loss exceeds {LOSS_SPIKE_RATIO:g}x prior best",
                                   **position, metric="val_loss", value=loss,
                                   best=self.best, threshold_ratio=LOSS_SPIKE_RATIO)
        if loss > 0 and (self.best is None or loss < self.best):
            self.best = loss

    @classmethod
    def from_history(cls, history) -> "ValidationHealth":
        health = cls()
        for record in history:
            health.observe(record)
        return health