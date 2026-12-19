"""Regression cases for actual-rate BD-rate comparisons."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluation.bd_rate import compare_curves  # noqa: E402


def test_identical_and_scaled_rates_share_interval():
    reference = [(0.2, 28), (0.4, 30), (0.8, 32), (1.6, 34)]
    reduced = [(rate * 0.8, psnr) for rate, psnr in reference]
    result = compare_curves(reference, {"same": reference, "smaller": reduced})
    assert result["psnr_interval_db"] == [28, 34]
    assert result["candidates"]["same"]["bd_rate_percent"] == pytest.approx(0, abs=1e-10)
    assert result["candidates"]["smaller"]["bd_rate_percent"] == pytest.approx(-20)


def test_dominated_points_are_reported():
    reference = [(0.2, 28), (0.4, 30), (0.8, 32), (1.6, 34)]
    candidate = reference + [(0.9, 31), (0.4, 29)]
    result = compare_curves(reference, {"candidate": candidate})
    assert result["candidates"]["candidate"]["dropped_indices"] == [4, 5]
    assert result["candidates"]["candidate"]["bd_rate_percent"] == pytest.approx(0)


def test_reject_invalid_or_insufficient_overlap():
    reference = [(0.2, 28), (0.4, 30), (0.8, 32), (1.6, 34)]
    with pytest.raises(ValueError, match="positive"):
        compare_curves(reference, {"bad": [(0, 28), *reference[1:]]})
    with pytest.raises(ValueError, match="four"):
        compare_curves(reference, {"bad": reference[:3]})
    with pytest.raises(ValueError, match="overlap"):
        compare_curves(reference, {"far": [(rate, psnr + 10) for rate, psnr in reference]})