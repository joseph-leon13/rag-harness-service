"""Builders for run artifacts: manifests, items, summaries and decision rules."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime

import pytest

from rag_harness_service.evals.metrics.stats import latency_percentiles, summarize_values
from rag_harness_service.evals.runs.storage import RunData
from rag_harness_service.evals.schemas import (
    DatasetRef,
    DecisionRules,
    EnvironmentInfo,
    ItemResult,
    RunManifest,
    RunSummary,
    ServedModel,
)

PRIMARY = "ndcg@10"


@dataclass
class RunSpec:
    """`queries` maps query_id -> (tags, {metric: value})."""

    queries: Mapping[str, tuple[Sequence[str], Mapping[str, float | None]]]
    run_id: str = "run-a"
    config_hash: str = "c0ffee000000feed"
    dataset_sha: str = "d" * 64
    dataset_name: str = "tiny"
    split: str = "test"
    counts: Mapping[str, int] = field(default_factory=dict)
    e2e: Mapping[str, float] | None = None
    database: str | None = "h:5432/rag_eval"


def make_rules(**overrides: object) -> DecisionRules:
    fields: dict[str, object] = {
        "schema_version": 1,
        "registered": date(2026, 1, 1),
        "primary_metric": PRIMARY,
        "decision_split": "test",
        "datasets": ["tiny"],
        "adopt_macro_mean_delta_min": 0.01,
        "adopt_pooled_ci_lower_gt": 0.0,
        "max_single_dataset_drop": 0.02,
        "hard_zero": ["hidden_leaks", "permission_violations"],
        "bm25_sanity_band": {},
        "n_resamples": 400,
        "confidence": 0.95,
        "seed": 7,
        "ci_abs_tolerance": 1e-6,
    }
    fields.update(overrides)
    return DecisionRules.model_validate(fields)


def build_run(spec: RunSpec) -> RunData:
    dataset = DatasetRef(
        name=spec.dataset_name,
        version="1",
        split=spec.split,
        sha256=spec.dataset_sha,
        license="CC0",
        n_docs=10,
        n_queries=len(spec.queries),
    )
    manifest = RunManifest(
        run_id=spec.run_id,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        kind="retrieval",
        dataset=dataset,
        config_hash=spec.config_hash,
        index_fingerprint="f" * 16,
        config={"retrieval": {"mode": "dense"}},
        environment=EnvironmentInfo(
            backend="memory",
            package_version="0.0.0",
            git_sha=None,
            git_dirty=None,
            python="3.12",
            platform="linux",
            database=spec.database,
            embedding_endpoint=None,
        ),
        served_models=[ServedModel(alias="embed", model_id="id-1", model_name="m-1")],
        depth_chunks=200,
        depth_docs=100,
        seed=1,
    )
    items = [
        ItemResult(
            query_id=query_id,
            tenant_key="main",
            tags=sorted(tags),
            ranking=["d1"],
            metrics=dict(metrics),
            miss_tags={},
            hidden_leaks=[],
            permission_violations=0,
            query_redacted=False,
            stage_ms={"retrieve": 5.0},
            total_ms=5.0,
        )
        for query_id, (tags, metrics) in spec.queries.items()
    ]
    metric_names = sorted({m for item in items for m in item.metrics})
    summary = RunSummary(
        run_id=spec.run_id,
        config_hash=spec.config_hash,
        dataset=dataset,
        metrics={
            m: summarize_values([i.metrics.get(m) for i in items], n_resamples=100, seed=1)
            for m in metric_names
        },
        by_tag={},
        miss_tag_counts={},
        latency_ms={"total": latency_percentiles([i.total_ms for i in items])},
        counts={
            "queries": len(items),
            "excluded_no_relevant": 0,
            "hidden_leaks": 0,
            "permission_violations": 0,
            "stage_errors": 0,
            **spec.counts,
        },
        e2e=None if spec.e2e is None else dict(spec.e2e),
    )
    return RunData(manifest=manifest, items=items, summary=summary)


@pytest.fixture
def run_factory() -> Callable[..., RunData]:
    def factory(queries, **kwargs: object) -> RunData:
        return build_run(RunSpec(queries=queries, **kwargs))

    return factory


@pytest.fixture
def rules_factory() -> Callable[..., DecisionRules]:
    return make_rules
