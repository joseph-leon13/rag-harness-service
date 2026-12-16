"""Run artifact schemas shared by slices E1 (metrics, storage, compare, gate) and E4 (runner)."""

import re
from datetime import date, datetime
from typing import Annotated, Any, Final, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

Metric = str  # "hit@k" "recall@k" "precision@k" "mrr@10" "ndcg@10" "map@100", k in K_VALUES
K_VALUES: Final = (1, 3, 5, 10, 100)
Outcome = Literal["correct", "wrong", "couldnt_confirm", "honest_refusal"]
MissTag = Literal[
    "hit",
    "ranked_too_low",
    "fused_out",
    "never_fetched",
    "filtered",
    "hidden_expected",
    "absent_from_index",
]

_DATABASE_RE: Final = re.compile(r"^[^\s@/:?#]+(:\d+)?/[^\s@/:?#]+$")  # host[:port]/dbname
_ENDPOINT_RE: Final = re.compile(r"^https?://[^\s@/?#]+$")  # scheme://host[:port]


def _database_location_only(value: str | None) -> str | None:
    if value is not None and not _DATABASE_RE.fullmatch(value):
        raise ValueError("database must be host[:port]/dbname only (no credentials, no options)")
    return value


def _endpoint_origin_only(value: str | None) -> str | None:
    if value is not None and not _ENDPOINT_RE.fullmatch(value):
        raise ValueError("embedding_endpoint must be scheme://host[:port] only")
    return value


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DatasetRef(_Frozen):
    name: str
    version: str
    split: str
    sha256: str
    license: str
    n_docs: int
    n_queries: int


class EnvironmentInfo(_Frozen):
    backend: Literal["memory", "postgres"]
    package_version: str
    git_sha: str | None
    git_dirty: bool | None
    python: str
    platform: str
    # Credential-free by construction: the validators refuse a userinfo part, a query string or a
    # path, so a connection URL can never reach a committed or shared artifact.
    database: Annotated[str | None, AfterValidator(_database_location_only)]  # "host:port/dbname"
    embedding_endpoint: Annotated[
        str | None, AfterValidator(_endpoint_origin_only)
    ]  # "scheme://host:port"


_SERVED_TEXT_RE: Final = re.compile(r"^[!-~]{1,200}$")  # printable ASCII, no spaces


def _served_text(value: str) -> str:
    if not _SERVED_TEXT_RE.fullmatch(value):
        raise ValueError("must be 1-200 printable ASCII characters without spaces")
    return value


ServedText = Annotated[str, AfterValidator(_served_text)]


class ServedModel(_Frozen):
    """The real model behind an alias, as the Gateway reported it on the run's own responses."""

    alias: ServedText  # "embed"
    model_id: ServedText  # the Gateway deployment id (model_info.id in its config)
    model_name: ServedText  # the provider model the Gateway config names for that deployment


def _sorted_unique(models: list[ServedModel]) -> list[ServedModel]:
    keys = [(m.alias, m.model_id, m.model_name) for m in models]
    if len(set(keys)) != len(keys):
        raise ValueError("served_models must not repeat an entry")
    return sorted(models, key=lambda m: (m.alias, m.model_id, m.model_name))


class RunManifest(_Frozen):
    schema_version: Literal[1] = 1
    run_id: str
    created_at: datetime
    kind: Literal["retrieval", "e2e"]
    dataset: DatasetRef
    config_hash: str  # digest(config); excludes environment
    index_fingerprint: str  # digest(dataset sha, embedding identity, analyzer, chunker)
    config: dict[str, Any]  # canonical: retrieval, profile{name,version,checksum},
    # embedding{identity,query_prefix_sha}, depth, k_values
    environment: EnvironmentInfo
    # Every model that answered during the run. Required: a result that cannot say which model
    # produced it is not comparable once an alias is pointed at another model.
    served_models: Annotated[list[ServedModel], Field(min_length=1), AfterValidator(_sorted_unique)]
    depth_chunks: int  # 200
    depth_docs: int  # 100
    seed: int
    repeats: int = 1


class E2EAttempt(_Frozen):
    """One answer attempt. Unlike every other run field it carries TEXT: the question, the
    passages the model was given and its answer. Such a run file is local (`.cache/rag-eval`,
    gitignored) and `rag-eval freeze` refuses it unless told to include the text."""

    outcome: Outcome
    leak: bool
    answer: str
    latency_ms: float
    question: str  # the redacted question exactly as the service used it
    contexts: list[str]  # the redacted text of the chunks given to the model, in prompt order
    reference: (
        str | None
    )  # the first expected value (the canonical answer); None for an expected refusal


class ItemResult(_Frozen):
    query_id: str
    tenant_key: str
    tags: list[str]
    ranking: list[str]  # unique doc ids, best first, <= depth_docs
    metrics: dict[Metric, float | None]
    miss_tags: dict[str, MissTag]  # gold doc -> tag
    hidden_leaks: list[str]  # hidden gold doc ids that appeared (must be [])
    permission_violations: int
    query_redacted: bool
    stage_ms: dict[str, float]
    total_ms: float
    e2e: list[E2EAttempt] | None = None


class MetricSummary(_Frozen):
    mean: float | None
    ci_low: float | None
    ci_high: float | None
    n: int


class RunSummary(_Frozen):
    run_id: str
    config_hash: str
    dataset: DatasetRef
    metrics: dict[Metric, MetricSummary]
    by_tag: dict[str, dict[Metric, MetricSummary]]
    miss_tag_counts: dict[MissTag, int]
    latency_ms: dict[str, dict[str, float]]  # stage -> {"p50","p90","p95","p99","max"}
    # queries, excluded_no_relevant, hidden_leaks, permission_violations, stage_errors
    counts: dict[str, int]
    e2e: dict[str, float] | None = None  # bucket rates, all_n_correct_rate, leak_count


class DecisionRules(_Frozen):  # benchmarks/decision_rules.yaml
    schema_version: Literal[1]
    registered: date
    primary_metric: Metric
    decision_split: str
    datasets: list[str]
    adopt_macro_mean_delta_min: float
    adopt_pooled_ci_lower_gt: float
    max_single_dataset_drop: float
    hard_zero: list[str]
    bm25_sanity_band: dict[str, tuple[float, float]]
    n_resamples: int
    confidence: float
    seed: int
    ci_abs_tolerance: float
