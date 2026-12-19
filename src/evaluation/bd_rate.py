"""Compare actual-rate PSNR curves with shape-preserving BD-rate interpolation."""

import math
from collections.abc import Mapping, Sequence

import numpy as np
from scipy.interpolate import PchipInterpolator


def _frontier(points: Sequence[tuple[float, float]]) -> tuple[list[tuple[float, float]], list[int]]:
    indexed = []
    for index, (rate, psnr) in enumerate(points):
        rate, psnr = float(rate), float(psnr)
        if not math.isfinite(rate) or not math.isfinite(psnr) or rate <= 0:
            raise ValueError("Rates must be positive and all curve values must be finite")
        indexed.append((rate, psnr, index))
    indexed.sort(key=lambda point: (point[0], -point[1], point[2]))
    kept, dropped = [], []
    best_psnr = -math.inf
    last_rate = None
    for rate, psnr, index in indexed:
        if rate == last_rate or psnr <= best_psnr:
            dropped.append(index)
            continue
        kept.append((rate, psnr))
        best_psnr, last_rate = psnr, rate
    if len(kept) < 4:
        raise ValueError("Each curve needs at least four distinct non-dominated points")
    return kept, sorted(dropped)


def compare_curves(reference: Sequence[tuple[float, float]],
                   candidates: Mapping[str, Sequence[tuple[float, float]]],
                   *, min_overlap_db: float = 1.0) -> dict:
    """Return BD-rate percentages over one shared PSNR interval without extrapolation.

    Each input point is (actual_bpp, psnr_db). Dominated points are identified by
    their original zero-based indices and excluded before interpolation.
    """
    if not candidates or not math.isfinite(min_overlap_db) or min_overlap_db < 0:
        raise ValueError("Candidates and a non-negative finite minimum overlap are required")
    reference_points, reference_dropped = _frontier(reference)
    curves = {name: _frontier(points) for name, points in candidates.items()}
    all_points = [reference_points, *(curve[0] for curve in curves.values())]
    lower = max(points[0][1] for points in all_points)
    upper = min(points[-1][1] for points in all_points)
    if upper <= lower or upper - lower < min_overlap_db:
        raise ValueError("Insufficient common PSNR overlap; no BD-rate was calculated")

    def integral(points):
        rates = np.asarray([point[0] for point in points], dtype=float)
        quality = np.asarray([point[1] for point in points], dtype=float)
        return float(PchipInterpolator(quality, np.log(rates), extrapolate=False).integrate(lower, upper))

    baseline = integral(reference_points)
    results = {}
    for name, (points, dropped) in curves.items():
        difference = (integral(points) - baseline) / (upper - lower)
        results[name] = {"bd_rate_percent": 100 * math.expm1(difference), "dropped_indices": dropped}
    return {
        "psnr_interval_db": [lower, upper], "interpolation": "PCHIP on log BPP vs PSNR",
        "reference_dropped_indices": reference_dropped, "candidates": results,
    }