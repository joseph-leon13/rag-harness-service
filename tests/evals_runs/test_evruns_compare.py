"""compare and gate: refusals, deltas with paired CIs, the verdict, the CI gate and exit codes."""

import json
from dataclasses import replace

import pytest

from rag_harness_service.evals.runs.compare import (
    EXIT_GATE_FAILED,
    EXIT_OK,
    EXIT_REFUSED,
    ComparisonRefused,
    compare,
    gate,
    render_json,
    render_markdown,
)

N = 30


def queries(value_of, *, tag_of=lambda i: "even" if i % 2 == 0 else "odd") -> dict:
    """q00..q29 with ndcg@10 = value_of(i) and a second metric that mirrors it."""
    return {
        f"q{i:02d}": ([tag_of(i)], {"ndcg@10": value_of(i), "hit@1": float(i < 15)})
        for i in range(N)
    }


BASE = queries(lambda i: 0.5)


def test_runs_of_a_different_dataset_are_refused(run_factory, rules_factory) -> None:
    baseline = run_factory(BASE)
    candidate = run_factory(BASE, run_id="run-b", dataset_sha="e" * 64)

    with pytest.raises(ComparisonRefused, match="different dataset") as caught:
        compare(baseline, candidate, rules_factory())

    assert caught.value.exit_code == EXIT_REFUSED == 2


def test_runs_of_a_different_split_are_refused(run_factory, rules_factory) -> None:
    candidate = run_factory(BASE, run_id="run-b", split="dev")

    with pytest.raises(ComparisonRefused, match="different split"):
        compare(run_factory(BASE), candidate, rules_factory())


def test_runs_of_a_different_query_set_are_refused(run_factory, rules_factory) -> None:
    fewer = {k: v for k, v in list(BASE.items())[:-1]}

    with pytest.raises(ComparisonRefused, match="different query set"):
        compare(run_factory(BASE), run_factory(fewer, run_id="run-b"), rules_factory())


def test_identical_runs_have_zero_deltas_and_no_verdict_to_adopt(
    run_factory, rules_factory
) -> None:
    report = compare(run_factory(BASE), run_factory(BASE, run_id="run-b"), rules_factory())

    assert {m.metric for m in report.metrics} == {"ndcg@10", "hit@1"}
    assert all((m.delta, m.ci_low, m.ci_high) == (0.0, 0.0, 0.0) for m in report.metrics)
    assert report.regressed == []
    assert report.verdict == "INCONCLUSIVE"
    assert any("below the required" in reason for reason in report.reasons)


def test_a_clear_improvement_is_adopted(run_factory, rules_factory) -> None:
    better = queries(lambda i: 0.6)

    report = compare(run_factory(BASE), run_factory(better, run_id="run-b"), rules_factory())

    primary = next(m for m in report.metrics if m.metric == "ndcg@10")
    assert primary.delta == pytest.approx(0.1)
    assert primary.n == N
    assert report.verdict == "ADOPT"


def test_a_clear_regression_is_rejected(run_factory, rules_factory) -> None:
    worse = queries(lambda i: 0.4)

    report = compare(run_factory(BASE), run_factory(worse, run_id="run-b"), rules_factory())

    assert report.verdict == "REJECT"
    assert len(report.regressed) == 10  # only the top 10 of 30 regressed queries
    assert report.regressed[0].delta == pytest.approx(-0.1)


def test_a_noisy_gain_with_an_interval_across_zero_is_inconclusive(
    run_factory, rules_factory
) -> None:
    noisy = queries(lambda i: 1.0 if i < 3 else 0.48)  # mean +0.032 from 3 big wins

    report = compare(run_factory(BASE), run_factory(noisy, run_id="run-b"), rules_factory())

    primary = next(m for m in report.metrics if m.metric == "ndcg@10")
    assert primary.delta == pytest.approx((3 * 0.5 - 27 * 0.02) / N)
    assert primary.ci_low is not None and primary.ci_low < 0.0 < primary.ci_high
    assert report.verdict == "INCONCLUSIVE"


def test_a_hard_zero_counter_rejects_even_a_better_run(run_factory, rules_factory) -> None:
    better = queries(lambda i: 0.9)
    candidate = run_factory(better, run_id="run-b", counts={"hidden_leaks": 2})

    report = compare(run_factory(BASE), candidate, rules_factory())

    assert report.verdict == "REJECT"
    assert any("hidden_leaks is 2" in reason for reason in report.reasons)
    assert report.hard_zero["hidden_leaks"] == 2.0


def test_a_hard_zero_counter_may_come_from_the_e2e_block(run_factory, rules_factory) -> None:
    rules = rules_factory(hard_zero=["hidden_leaks", "leak_count"])
    leaking = run_factory(BASE, run_id="run-b", e2e={"leak_count": 1.0})

    assert compare(run_factory(BASE), leaking, rules).verdict == "REJECT"


def test_a_hard_zero_counter_the_run_does_not_report_is_a_failure(
    run_factory, rules_factory
) -> None:
    rules = rules_factory(hard_zero=["hidden_leaks", "leak_count"])

    report = compare(run_factory(BASE), run_factory(BASE, run_id="run-b"), rules)

    assert report.verdict == "REJECT"
    assert report.hard_zero["leak_count"] is None
    assert any("leak_count is not reported" in reason for reason in report.reasons)


def test_adoption_needs_the_decision_split_and_a_registered_dataset(
    run_factory, rules_factory
) -> None:
    better = queries(lambda i: 0.6)
    baseline, candidate = run_factory(BASE), run_factory(better, run_id="run-b")

    unregistered = compare(baseline, candidate, rules_factory(datasets=["other"]))
    wrong_split = compare(baseline, candidate, rules_factory(decision_split="holdout"))

    assert unregistered.verdict == wrong_split.verdict == "INCONCLUSIVE"


def test_top_regressed_queries_are_the_worst_first_and_capped(run_factory, rules_factory) -> None:
    candidate = queries(lambda i: 0.5 - 0.01 * i)  # q00 unchanged, q29 down 0.29

    report = compare(run_factory(BASE), run_factory(candidate, run_id="run-b"), rules_factory())

    assert [q.query_id for q in report.regressed] == [f"q{i:02d}" for i in range(29, 19, -1)]
    assert report.regressed[0].delta == pytest.approx(-0.29)
    assert report.regressed[0].tags == ["odd"]


def test_per_tag_deltas_use_the_primary_metric(run_factory, rules_factory) -> None:
    candidate = queries(lambda i: 0.7 if i % 2 == 0 else 0.5)

    report = compare(run_factory(BASE), run_factory(candidate, run_id="run-b"), rules_factory())

    by_tag = {t.tag: t for t in report.by_tag}
    assert by_tag["even"].delta == pytest.approx(0.2) and by_tag["even"].n == N // 2
    assert by_tag["odd"].delta == 0.0


def test_a_query_with_an_undefined_metric_is_left_out_of_that_metric(
    run_factory, rules_factory
) -> None:
    base = {k: ([], {"ndcg@10": 0.5}) for k in ("a", "b", "c")}
    base["c"] = ([], {"ndcg@10": None})
    better = {
        k: ([], {"ndcg@10": 0.7 if v[1]["ndcg@10"] is not None else None}) for k, v in base.items()
    }

    report = compare(run_factory(base), run_factory(better, run_id="run-b"), rules_factory())

    primary = report.metrics[0]
    assert (primary.n, primary.delta) == (2, pytest.approx(0.2))


def test_the_primary_metric_missing_from_the_runs_is_inconclusive(
    run_factory, rules_factory
) -> None:
    report = compare(
        run_factory(BASE), run_factory(BASE, run_id="run-b"), rules_factory(primary_metric="mrr@10")
    )

    assert report.verdict == "INCONCLUSIVE"
    assert "mrr@10 is not defined" in report.reasons[0]


def test_reports_render_as_markdown_and_parseable_json(run_factory, rules_factory) -> None:
    report = compare(
        run_factory(BASE), run_factory(queries(lambda i: 0.6), run_id="run-b"), rules_factory()
    )

    markdown = render_markdown(report)
    parsed = json.loads(render_json(report))

    assert "ADOPT" in markdown and "| ndcg@10 |" in markdown and "## By tag" in markdown
    assert parsed["verdict"] == "ADOPT" and parsed["dataset"] == "tiny"
    assert parsed["metrics"][0]["metric"] in {"hit@1", "ndcg@10"}


# --- gate --------------------------------------------------------------------------------------


def test_a_candidate_that_reproduces_the_baseline_passes_the_gate(
    run_factory, rules_factory
) -> None:
    result = gate(run_factory(BASE), run_factory(BASE, run_id="run-b"), rules_factory())

    assert (result.exit_code, result.failures) == (EXIT_OK, [])


def test_the_gate_fails_when_a_metric_leaves_the_tolerance(run_factory, rules_factory) -> None:
    drifted = queries(lambda i: 0.5 + 1e-3)

    result = gate(run_factory(BASE), run_factory(drifted, run_id="run-b"), rules_factory())

    assert result.exit_code == EXIT_GATE_FAILED == 1
    assert any("ndcg@10" in failure for failure in result.failures)


def test_the_gate_tolerates_a_drift_inside_ci_abs_tolerance(run_factory, rules_factory) -> None:
    drifted = queries(lambda i: 0.5 + 1e-9)

    result = gate(run_factory(BASE), run_factory(drifted, run_id="run-b"), rules_factory())

    assert result.exit_code == EXIT_OK


def test_the_gate_catches_an_improvement_too(run_factory, rules_factory) -> None:
    result = gate(
        run_factory(BASE), run_factory(queries(lambda i: 0.9), run_id="run-b"), rules_factory()
    )

    assert result.exit_code == EXIT_GATE_FAILED


def test_the_gate_fails_on_a_hard_zero_counter(run_factory, rules_factory) -> None:
    candidate = run_factory(BASE, run_id="run-b", counts={"permission_violations": 1})

    result = gate(run_factory(BASE), candidate, rules_factory())

    assert result.exit_code == EXIT_GATE_FAILED
    assert any("permission_violations" in failure for failure in result.failures)


def test_the_gate_fails_on_a_metric_missing_from_the_candidate(run_factory, rules_factory) -> None:
    fewer = {k: (tags, {"ndcg@10": m["ndcg@10"]}) for k, (tags, m) in BASE.items()}

    result = gate(run_factory(BASE), run_factory(fewer, run_id="run-b"), rules_factory())

    assert result.exit_code == EXIT_GATE_FAILED
    assert any("hit@1 is missing" in failure for failure in result.failures)


def test_the_gate_fails_when_the_baseline_was_frozen_from_another_config(
    run_factory, rules_factory
) -> None:
    candidate = run_factory(BASE, run_id="run-b", config_hash="a" * 16)

    result = gate(run_factory(BASE), candidate, rules_factory())

    assert result.exit_code == EXIT_GATE_FAILED
    assert "config differs" in result.failures[0]


def _tampered(run, *, mean: float | None, metric: str = "ndcg@10"):
    metrics = dict(run.summary.metrics)
    metrics[metric] = metrics[metric].model_copy(update={"mean": mean})
    return replace(run, summary=run.summary.model_copy(update={"metrics": metrics}))


@pytest.mark.parametrize("which", ["baseline", "candidate"])
def test_a_summary_that_disagrees_with_its_items_is_refused_by_gate_and_compare(
    run_factory, rules_factory, which: str
) -> None:
    baseline, candidate = run_factory(BASE), run_factory(BASE, run_id="run-b")
    forged = _tampered(baseline if which == "baseline" else candidate, mean=0.5 + 1e-6)
    pair = (forged, candidate) if which == "baseline" else (baseline, forged)

    result = gate(*pair, rules_factory())
    with pytest.raises(ComparisonRefused, match=f"the {which} summary.json disagrees"):
        compare(*pair, rules_factory())

    assert result.exit_code == EXIT_REFUSED == 2
    assert "ndcg@10" in result.failures[0] and which in result.failures[0]


def test_a_summary_mean_that_should_be_undefined_is_refused(run_factory, rules_factory) -> None:
    baseline = run_factory(BASE)

    result = gate(
        _tampered(baseline, mean=None), run_factory(BASE, run_id="run-b"), rules_factory()
    )

    assert result.exit_code == EXIT_REFUSED


def test_a_summary_inside_float_noise_of_its_items_is_accepted(run_factory, rules_factory) -> None:
    baseline = run_factory(BASE)

    result = gate(
        _tampered(baseline, mean=0.5 + 1e-12), run_factory(BASE, run_id="run-b"), rules_factory()
    )

    assert result.exit_code == EXIT_OK


def test_the_gate_refuses_runs_that_are_not_comparable_with_exit_two(
    run_factory, rules_factory
) -> None:
    candidate = run_factory(BASE, run_id="run-b", dataset_sha="e" * 64)

    result = gate(run_factory(BASE), candidate, rules_factory())

    assert result.exit_code == EXIT_REFUSED
    assert "different dataset" in result.failures[0]
