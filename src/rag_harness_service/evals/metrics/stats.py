"""Bootstrap confidence intervals, paired deltas and latency percentiles.

Both bootstraps draw from `numpy.random.Generator(PCG64(seed))`, so the same values and seed give
the same interval on any machine and any later run. Resamples are drawn in blocks to bound memory.
"""

import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from rag_harness_service.evals.schemas import MetricSummary

_BLOCK_CELLS = 2_000_000  # resample indices drawn per block (n_resamples x n values)
LATENCY_PERCENTILES = (50, 90, 95, 99)


class DeltaCI(NamedTuple):
    """Mean of (b - a) over paired items and its percentile-bootstrap interval."""

    delta: float
    ci_low: float
    ci_high: float


def _check_settings(n_resamples: int, confidence: float) -> None:
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be at least 1, got {n_resamples}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")


def _bootstrap_means(values: np.ndarray, *, n_resamples: int, seed: int) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed))
    n = len(values)
    block = max(1, _BLOCK_CELLS // n)
    means = np.empty(n_resamples)
    for start in range(0, n_resamples, block):
        stop = min(start + block, n_resamples)
        indices = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = values[indices].mean(axis=1)
    return means


def _interval(means: np.ndarray, confidence: float) -> tuple[float, float]:
    tail = (1.0 - confidence) / 2.0 * 100.0
    low, high = np.percentile(means, [tail, 100.0 - tail])
    return float(low), float(high)


def percentile_bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int,
) -> tuple[float, float]:
    _check_settings(n_resamples, confidence)
    if not values:
        raise ValueError("cannot bootstrap an empty sample")
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError("cannot bootstrap non-finite values")
    return _interval(_bootstrap_means(array, n_resamples=n_resamples, seed=seed), confidence)


def paired_bootstrap_delta(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int,
) -> DeltaCI:
    """Delta = mean(b - a). One set of resample indices is applied to both arms (the pairing), so
    two identical runs give exactly (0.0, 0.0, 0.0)."""
    _check_settings(n_resamples, confidence)
    if len(a) != len(b):
        raise ValueError(f"paired samples differ in length: {len(a)} vs {len(b)}")
    if not a:
        raise ValueError("cannot bootstrap an empty sample")
    differences = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    if not np.isfinite(differences).all():
        raise ValueError("cannot bootstrap non-finite values")
    low, high = _interval(
        _bootstrap_means(differences, n_resamples=n_resamples, seed=seed), confidence
    )
    return DeltaCI(float(differences.mean()), low, high)


def latency_percentiles(values_ms: Sequence[float]) -> dict[str, float]:
    """Nearest-rank p50/p90/p95/p99 and max: every figure is an observed latency."""
    if not values_ms:
        raise ValueError("no latencies to summarize")
    ordered = sorted(values_ms)
    result = {
        f"p{p}": float(ordered[max(1, math.ceil(p / 100 * len(ordered))) - 1])
        for p in LATENCY_PERCENTILES
    }
    result["max"] = float(ordered[-1])
    return result


def summarize_values(
    values: Sequence[float | None],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int,
) -> MetricSummary:
    """Mean and bootstrap CI over the queries with a defined value; `None` values are excluded
    (the caller counts them). No defined value gives an all-None summary with n = 0."""
    defined = [value for value in values if value is not None]
    if not defined:
        return MetricSummary(mean=None, ci_low=None, ci_high=None, n=0)
    low, high = percentile_bootstrap_ci(
        defined, n_resamples=n_resamples, confidence=confidence, seed=seed
    )
    mean = float(np.mean(defined))
    # a constant sample can put a resample mean one ulp off the mean; the interval brackets it
    return MetricSummary(mean=mean, ci_low=min(low, mean), ci_high=max(high, mean), n=len(defined))
