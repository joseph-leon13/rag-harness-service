"""Bootstrap intervals, paired deltas and latency percentiles."""

import pytest

from rag_harness_service.evals.metrics import stats
from rag_harness_service.evals.metrics.stats import (
    latency_percentiles,
    paired_bootstrap_delta,
    percentile_bootstrap_ci,
    summarize_values,
)

SAMPLE = [0.0, 0.2, 0.5, 0.5, 0.7, 1.0, 1.0, 0.3, 0.9, 0.1]


def test_bootstrap_is_deterministic_for_a_seed_and_differs_across_seeds() -> None:
    first = percentile_bootstrap_ci(SAMPLE, n_resamples=500, seed=11)

    assert percentile_bootstrap_ci(SAMPLE, n_resamples=500, seed=11) == first
    assert percentile_bootstrap_ci(SAMPLE, n_resamples=500, seed=12) != first


def test_the_interval_contains_the_mean_and_is_ordered() -> None:
    low, high = percentile_bootstrap_ci(SAMPLE, seed=3)

    assert low <= sum(SAMPLE) / len(SAMPLE) <= high
    assert low < high


def test_a_wider_confidence_gives_a_wider_interval() -> None:
    narrow = percentile_bootstrap_ci(SAMPLE, confidence=0.5, seed=3)
    wide = percentile_bootstrap_ci(SAMPLE, confidence=0.99, seed=3)

    assert wide[0] <= narrow[0] and narrow[1] <= wide[1]


def test_a_constant_sample_has_a_degenerate_interval() -> None:
    assert percentile_bootstrap_ci([0.4] * 6, n_resamples=50, seed=1) == pytest.approx((0.4, 0.4))


def test_blocked_resampling_still_gives_a_valid_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stats, "_BLOCK_CELLS", 25)  # 2 resamples per block of n = 10

    low, high = percentile_bootstrap_ci(SAMPLE, n_resamples=101, seed=5)

    assert low <= sum(SAMPLE) / len(SAMPLE) <= high


def test_paired_delta_of_identical_runs_is_exactly_zero() -> None:
    assert paired_bootstrap_delta(SAMPLE, SAMPLE, n_resamples=300, seed=2) == (0.0, 0.0, 0.0)


def test_paired_delta_is_candidate_minus_baseline_and_uses_the_same_indices() -> None:
    shifted = [v + 0.1 for v in SAMPLE]

    delta, low, high = paired_bootstrap_delta(SAMPLE, shifted, n_resamples=300, seed=2)

    # a constant shift cancels only if both arms are resampled with the same indices
    assert delta == pytest.approx(0.1)
    assert low == pytest.approx(0.1) and high == pytest.approx(0.1)


def test_paired_delta_interval_brackets_a_noisy_delta() -> None:
    baseline = [0.5] * 20
    candidate = [0.9, 0.1] * 10

    delta, low, high = paired_bootstrap_delta(baseline, candidate, seed=4)

    assert delta == pytest.approx(0.0, abs=1e-12)
    assert low < 0.0 < high


@pytest.mark.parametrize(
    "call",
    [
        lambda: percentile_bootstrap_ci([], seed=1),
        lambda: percentile_bootstrap_ci([0.1, float("nan")], seed=1),
        lambda: percentile_bootstrap_ci([0.1], n_resamples=0, seed=1),
        lambda: percentile_bootstrap_ci([0.1], confidence=1.0, seed=1),
        lambda: paired_bootstrap_delta([0.1], [0.1, 0.2], seed=1),
        lambda: paired_bootstrap_delta([], [], seed=1),
        lambda: paired_bootstrap_delta([0.1], [float("inf")], seed=1),
    ],
)
def test_degenerate_input_is_refused(call) -> None:
    with pytest.raises(ValueError):
        call()


def test_latency_percentiles_are_nearest_rank_observed_values() -> None:
    assert latency_percentiles([float(v) for v in range(100, 0, -1)]) == {
        "p50": 50.0,
        "p90": 90.0,
        "p95": 95.0,
        "p99": 99.0,
        "max": 100.0,
    }
    assert latency_percentiles([4.0, 1.0, 3.0, 2.0]) == {
        "p50": 2.0,
        "p90": 4.0,
        "p95": 4.0,
        "p99": 4.0,
        "max": 4.0,
    }
    assert latency_percentiles([7.5]) == dict.fromkeys(("p50", "p90", "p95", "p99", "max"), 7.5)


def test_latency_percentiles_refuse_no_data() -> None:
    with pytest.raises(ValueError, match="no latencies"):
        latency_percentiles([])


def test_summary_excludes_undefined_values_and_reports_n() -> None:
    summary = summarize_values([1.0, None, 0.0, None, 0.5], n_resamples=200, seed=1)

    assert summary.n == 3
    assert summary.mean == pytest.approx(0.5)
    assert summary.ci_low is not None and summary.ci_high is not None
    assert summary.ci_low <= summary.mean <= summary.ci_high


def test_summary_of_nothing_defined_is_all_none() -> None:
    summary = summarize_values([None, None], seed=1)

    assert (summary.mean, summary.ci_low, summary.ci_high, summary.n) == (None, None, None, 0)


def test_a_constant_summary_brackets_its_mean_exactly() -> None:
    summary = summarize_values([0.1] * 7, n_resamples=100, seed=9)

    assert summary.ci_low <= summary.mean <= summary.ci_high
