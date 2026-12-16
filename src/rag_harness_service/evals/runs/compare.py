"""Compare two runs of ONE dataset, decide ADOPT / REJECT / INCONCLUSIVE, and gate a candidate.

Exit codes (`rag-eval compare` and `rag-eval gate` pass these through):
- 0: `gate` passed (`compare` always exits 0 once it produced a report);
- 1: `gate` failed (a hard-zero counter is not zero, a metric left `ci_abs_tolerance`, or the
  baseline was frozen from a different config);
- 2: refused: the runs are not comparable (different dataset sha256, split or query set), or a
  run's `summary.json` disagrees with the mean recomputed from its `items.jsonl` (a summary is
  never trusted over the items it claims to summarise).

Deltas are candidate minus baseline over the queries both runs hold a defined value for, with one
paired-bootstrap interval each (same resample indices on both arms).
"""

import math
from collections.abc import Mapping
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

from rag_harness_service.evals.metrics.stats import DeltaCI, paired_bootstrap_delta
from rag_harness_service.evals.runs.storage import RunData
from rag_harness_service.evals.schemas import DecisionRules, ItemResult, Metric

Verdict = Literal["ADOPT", "REJECT", "INCONCLUSIVE"]
EXIT_OK: Final = 0
EXIT_GATE_FAILED: Final = 1
EXIT_REFUSED: Final = 2
TOP_REGRESSED: Final = 10


class ComparisonRefused(ValueError):
    """The two runs cannot be compared; maps to exit code 2."""

    exit_code = EXIT_REFUSED


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MetricDelta(_Frozen):
    metric: Metric
    baseline_mean: float | None
    candidate_mean: float | None
    delta: float | None
    ci_low: float | None
    ci_high: float | None
    n: int  # queries with a defined value in both runs


class TagDelta(_Frozen):
    """Delta of the primary metric within the queries carrying one tag."""

    tag: str
    delta: float | None
    ci_low: float | None
    ci_high: float | None
    n: int


class RegressedQuery(_Frozen):
    query_id: str
    baseline: float
    candidate: float
    delta: float
    tags: list[str]


class ComparisonReport(_Frozen):
    dataset: str
    split: str
    dataset_sha256: str
    baseline_run_id: str
    candidate_run_id: str
    primary_metric: Metric
    verdict: Verdict
    reasons: list[str]
    n_queries: int
    hard_zero: dict[str, float | None]  # candidate counters; None = not reported by the run
    metrics: list[MetricDelta]
    by_tag: list[TagDelta]
    regressed: list[RegressedQuery]


class GateResult(_Frozen):
    exit_code: int
    failures: list[str]


def _check_comparable(baseline: RunData, candidate: RunData) -> None:
    left, right = baseline.manifest.dataset, candidate.manifest.dataset
    if (left.name, left.sha256) != (right.name, right.sha256):
        raise ComparisonRefused(
            f"different dataset: {left.name}@{left.sha256[:12]} vs {right.name}@{right.sha256[:12]}"
        )
    if left.split != right.split:
        raise ComparisonRefused(f"different split: {left.split!r} vs {right.split!r}")
    queries_a = {item.query_id for item in baseline.items}
    queries_b = {item.query_id for item in candidate.items}
    if queries_a != queries_b:
        raise ComparisonRefused(
            f"different query set: {len(queries_a - queries_b)} only in the baseline, "
            f"{len(queries_b - queries_a)} only in the candidate"
        )


SUMMARY_MEAN_TOLERANCE: Final = 1e-9


def _check_summary(run: RunData, role: str) -> None:
    """Refuse a run whose summary means differ from the means of its own items."""
    for metric, summarized in sorted(run.summary.metrics.items()):
        defined = [v for item in run.items if (v := item.metrics.get(metric)) is not None]
        recomputed = math.fsum(defined) / len(defined) if defined else None
        if (recomputed is None) != (summarized.mean is None) or (
            recomputed is not None
            and summarized.mean is not None
            and abs(recomputed - summarized.mean) > SUMMARY_MEAN_TOLERANCE
        ):
            raise ComparisonRefused(
                f"the {role} summary.json disagrees with its items.jsonl on {metric}: "
                f"summary {summarized.mean}, recomputed {recomputed}"
            )


def _check_runs(baseline: RunData, candidate: RunData) -> None:
    _check_comparable(baseline, candidate)
    _check_summary(baseline, "baseline")
    _check_summary(candidate, "candidate")


def _paired_values(
    baseline: Mapping[str, ItemResult],
    candidate: Mapping[str, ItemResult],
    metric: Metric,
    *,
    tag: str | None = None,
) -> tuple[list[str], list[float], list[float]]:
    ids: list[str] = []
    a_values: list[float] = []
    b_values: list[float] = []
    for query_id in sorted(baseline):
        a_item, b_item = baseline[query_id], candidate[query_id]
        if tag is not None and tag not in a_item.tags:
            continue
        a_value, b_value = a_item.metrics.get(metric), b_item.metrics.get(metric)
        if a_value is None or b_value is None:
            continue
        ids.append(query_id)
        a_values.append(a_value)
        b_values.append(b_value)
    return ids, a_values, b_values


def _delta(a_values: list[float], b_values: list[float], rules: DecisionRules) -> DeltaCI | None:
    if not a_values:
        return None
    return paired_bootstrap_delta(
        a_values,
        b_values,
        n_resamples=rules.n_resamples,
        confidence=rules.confidence,
        seed=rules.seed,
    )


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def hard_zero_counters(run: RunData, rules: DecisionRules) -> dict[str, float | None]:
    """Each hard-zero counter of the run: from `counts`, else from the e2e block. A counter the
    run does not report is None, which `violations` treats as a failure (not as a pass)."""
    found: dict[str, float | None] = {}
    for name in rules.hard_zero:
        if name in run.summary.counts:
            found[name] = float(run.summary.counts[name])
        elif run.summary.e2e is not None and name in run.summary.e2e:
            found[name] = float(run.summary.e2e[name])
        else:
            found[name] = None
    return found


def hard_zero_violations(counters: Mapping[str, float | None]) -> list[str]:
    return [
        f"hard-zero counter {name} is not reported by the run"
        if value is None
        else f"hard-zero counter {name} is {value:g}, must be 0"
        for name, value in counters.items()
        if value is None or value != 0
    ]


def _decide(
    primary: MetricDelta,
    counters: Mapping[str, float | None],
    baseline: RunData,
    rules: DecisionRules,
) -> tuple[Verdict, list[str]]:
    """Single-dataset reading of the pre-registered rule: the macro mean delta and the pooled CI
    are this dataset's delta and CI."""
    violations = hard_zero_violations(counters)
    if violations:
        return "REJECT", violations
    if primary.delta is None or primary.ci_low is None or primary.ci_high is None:
        return "INCONCLUSIVE", [f"{rules.primary_metric} is not defined in both runs"]
    if primary.delta < -rules.max_single_dataset_drop:
        return "REJECT", [
            f"{rules.primary_metric} fell {-primary.delta:.4f}, more than the allowed "
            f"{rules.max_single_dataset_drop:g}"
        ]
    if primary.ci_high < 0:
        return "REJECT", [
            f"{rules.primary_metric} delta {primary.delta:+.4f} has a CI wholly below zero "
            f"[{primary.ci_low:+.4f}, {primary.ci_high:+.4f}]"
        ]
    dataset = baseline.manifest.dataset
    if dataset.split != rules.decision_split:
        return "INCONCLUSIVE", [
            f"split {dataset.split!r} is not the decision split {rules.decision_split!r}"
        ]
    if dataset.name not in rules.datasets:
        return "INCONCLUSIVE", [f"dataset {dataset.name!r} is not in the registered datasets"]
    reasons: list[str] = []
    if primary.delta < rules.adopt_macro_mean_delta_min:
        reasons.append(
            f"mean delta {primary.delta:+.4f} is below the required "
            f"{rules.adopt_macro_mean_delta_min:g}"
        )
    if primary.ci_low <= rules.adopt_pooled_ci_lower_gt:
        reasons.append(
            f"CI lower bound {primary.ci_low:+.4f} is not above {rules.adopt_pooled_ci_lower_gt:g}"
        )
    if reasons:
        return "INCONCLUSIVE", reasons
    return "ADOPT", [
        f"{rules.primary_metric} delta {primary.delta:+.4f}, CI "
        f"[{primary.ci_low:+.4f}, {primary.ci_high:+.4f}] clears the registered thresholds"
    ]


def compare(baseline: RunData, candidate: RunData, rules: DecisionRules) -> ComparisonReport:
    _check_runs(baseline, candidate)
    a_items = {item.query_id: item for item in baseline.items}
    b_items = {item.query_id: item for item in candidate.items}

    metric_names = sorted(set(baseline.summary.metrics) & set(candidate.summary.metrics))
    deltas: list[MetricDelta] = []
    for metric in metric_names:
        _, a_values, b_values = _paired_values(a_items, b_items, metric)
        result = _delta(a_values, b_values, rules)
        deltas.append(
            MetricDelta(
                metric=metric,
                baseline_mean=_mean(a_values),
                candidate_mean=_mean(b_values),
                delta=None if result is None else result.delta,
                ci_low=None if result is None else result.ci_low,
                ci_high=None if result is None else result.ci_high,
                n=len(a_values),
            )
        )

    primary_name = rules.primary_metric
    primary = next(
        (d for d in deltas if d.metric == primary_name),
        MetricDelta(
            metric=primary_name,
            baseline_mean=None,
            candidate_mean=None,
            delta=None,
            ci_low=None,
            ci_high=None,
            n=0,
        ),
    )

    tags = sorted({tag for item in baseline.items for tag in item.tags})
    by_tag: list[TagDelta] = []
    for tag in tags:
        _, a_values, b_values = _paired_values(a_items, b_items, primary_name, tag=tag)
        result = _delta(a_values, b_values, rules)
        by_tag.append(
            TagDelta(
                tag=tag,
                delta=None if result is None else result.delta,
                ci_low=None if result is None else result.ci_low,
                ci_high=None if result is None else result.ci_high,
                n=len(a_values),
            )
        )

    ids, a_values, b_values = _paired_values(a_items, b_items, primary_name)
    worst = sorted(
        (
            (b - a, query_id, a, b)
            for query_id, a, b in zip(ids, a_values, b_values, strict=True)
            if b < a
        ),
    )[:TOP_REGRESSED]
    regressed = [
        RegressedQuery(
            query_id=query_id, baseline=a, candidate=b, delta=d, tags=sorted(a_items[query_id].tags)
        )
        for d, query_id, a, b in worst
    ]

    counters = hard_zero_counters(candidate, rules)
    verdict, reasons = _decide(primary, counters, baseline, rules)
    dataset = baseline.manifest.dataset
    return ComparisonReport(
        dataset=dataset.name,
        split=dataset.split,
        dataset_sha256=dataset.sha256,
        baseline_run_id=baseline.manifest.run_id,
        candidate_run_id=candidate.manifest.run_id,
        primary_metric=primary_name,
        verdict=verdict,
        reasons=reasons,
        n_queries=len(a_items),
        hard_zero=counters,
        metrics=deltas,
        by_tag=by_tag,
        regressed=regressed,
    )


def gate(baseline: RunData, candidate: RunData, rules: DecisionRules) -> GateResult:
    """CI gate: the candidate must reproduce the frozen baseline within `ci_abs_tolerance` on
    every baseline metric and report zero for every hard-zero counter."""
    try:
        _check_runs(baseline, candidate)
    except ComparisonRefused as refusal:
        return GateResult(exit_code=EXIT_REFUSED, failures=[str(refusal)])

    failures: list[str] = []
    if baseline.manifest.config_hash != candidate.manifest.config_hash:
        failures.append(
            "config differs from the baseline's "
            f"({baseline.manifest.config_hash[:12]} vs {candidate.manifest.config_hash[:12]}): "
            "freeze a new baseline for the new config"
        )
    failures.extend(hard_zero_violations(hard_zero_counters(candidate, rules)))
    for metric, expected in sorted(baseline.summary.metrics.items()):
        actual = candidate.summary.metrics.get(metric)
        if actual is None:
            failures.append(f"{metric} is missing from the candidate")
        elif (expected.mean is None) != (actual.mean is None):
            failures.append(f"{metric} is {actual.mean} but the baseline has {expected.mean}")
        elif (
            expected.mean is not None
            and actual.mean is not None
            and abs(actual.mean - expected.mean) > rules.ci_abs_tolerance
        ):
            failures.append(
                f"{metric} is {actual.mean:.6f}, baseline {expected.mean:.6f}: "
                f"off by {abs(actual.mean - expected.mean):.6f} > {rules.ci_abs_tolerance:g}"
            )
    return GateResult(exit_code=EXIT_GATE_FAILED if failures else EXIT_OK, failures=failures)


def bm25_sanity(run: RunData, rules: DecisionRules) -> GateResult:
    """The pre-registered BM25 sanity check: a lexical-only run's primary metric must lie within
    the dataset's band, INCLUSIVE at both ends, or the analyzer is fixed before any hybrid
    decision. Refused (exit 2) for a run that is not lexical-only, is not on the rules' decision
    split, is limited to some queries, or whose dataset has no band; failed (exit 1) outside the
    band."""
    legs = run.manifest.config.get("retrieval", {}).get("legs")
    if legs != ["lexical"]:
        return GateResult(
            exit_code=EXIT_REFUSED,
            failures=[f"the sanity band applies to a lexical-only run; this run's legs: {legs}"],
        )
    manifest = run.manifest
    if manifest.dataset.split != rules.decision_split:
        return GateResult(
            exit_code=EXIT_REFUSED,
            failures=[
                f"the sanity band is for the {rules.decision_split!r} split; "
                f"this run is on {manifest.dataset.split!r}"
            ],
        )
    if "limit" in manifest.config:
        return GateResult(
            exit_code=EXIT_REFUSED,
            failures=[
                f"a limited run ({manifest.config['limit']} queries) cannot be sanity-checked"
            ],
        )
    name = run.manifest.dataset.name
    band = rules.bm25_sanity_band.get(name)
    if band is None:
        return GateResult(exit_code=EXIT_REFUSED, failures=[f"no sanity band for {name!r}"])
    summary = run.summary.metrics.get(rules.primary_metric)
    if summary is None or summary.mean is None:
        return GateResult(
            exit_code=EXIT_REFUSED, failures=[f"{rules.primary_metric} is missing from the run"]
        )
    low, high = band
    if not low <= summary.mean <= high:
        return GateResult(
            exit_code=EXIT_GATE_FAILED,
            failures=[
                f"{rules.primary_metric} is {summary.mean:.4f} on {name}, outside the band "
                f"[{low}, {high}]: fix the analyzer before any hybrid decision"
            ],
        )
    return GateResult(exit_code=EXIT_OK, failures=[])


def _cell(value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def render_json(report: ComparisonReport) -> str:
    return report.model_dump_json(indent=2) + "\n"


def render_markdown(report: ComparisonReport) -> str:
    lines = [
        f"# {report.dataset} ({report.split}): {report.verdict}",
        "",
        f"baseline `{report.baseline_run_id}` vs candidate `{report.candidate_run_id}`, "
        f"{report.n_queries} queries, dataset sha256 `{report.dataset_sha256[:12]}`",
        "",
        *[f"- {reason}" for reason in report.reasons],
        "",
        "## Metrics (candidate minus baseline, paired bootstrap CI)",
        "",
        "| metric | baseline | candidate | delta | CI low | CI high | n |",
        "|---|---|---|---|---|---|---|",
    ]
    for d in report.metrics:
        lines.append(
            f"| {d.metric} | {_cell(d.baseline_mean)} | {_cell(d.candidate_mean)} | "
            f"{_cell(d.delta, signed=True)} | {_cell(d.ci_low, signed=True)} | "
            f"{_cell(d.ci_high, signed=True)} | {d.n} |"
        )
    lines += [
        "",
        f"## By tag ({report.primary_metric})",
        "",
        "| tag | delta | CI low | CI high | n |",
        "|---|---|---|---|---|",
    ]
    for t in report.by_tag:
        lines.append(
            f"| {t.tag} | {_cell(t.delta, signed=True)} | {_cell(t.ci_low, signed=True)} | "
            f"{_cell(t.ci_high, signed=True)} | {t.n} |"
        )
    lines += [
        "",
        f"## Most regressed queries ({report.primary_metric})",
        "",
        "| query | baseline | candidate | delta | tags |",
        "|---|---|---|---|---|",
    ]
    for q in report.regressed:
        lines.append(
            f"| {q.query_id} | {q.baseline:.4f} | {q.candidate:.4f} | {q.delta:+.4f} | "
            f"{', '.join(q.tags)} |"
        )
    lines += ["", "## Hard-zero counters (candidate)", ""]
    lines += [f"- {name}: {_cell(value)}" for name, value in report.hard_zero.items()]
    return "\n".join(lines) + "\n"
