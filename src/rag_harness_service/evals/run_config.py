"""The run config file (`benchmarks/configs/*.yaml`) and the canonical config a manifest records.

A file without a `retrieval:` section describes dense-only retrieval:

    name: baseline_dense
    top_k: 10          # the k a gold document must rank within to count as a hit in its miss tag
    depth_chunks: 200  # chunks requested from retrieval per query
    depth_docs: 100    # documents kept in the ranking the metrics read
    seed: 20260101     # bootstrap seed for the summary intervals
    embedding:         # the alias and the parts of the embedding identity
      alias: embed

An optional `retrieval:` section selects the staged pipeline (legs, fusion, BM25) and a domain
profile; without it the run is dense-only retrieval, and its canonical config (hence its
`config_hash`) is exactly what it was before the section existed:

    retrieval:
      dense: true        # candidate legs: dense (default on), lexical, identifier (default off)
      lexical: true
      rrf_k: 60          # RRF constant; candidate_k: candidates each leg fetches
      candidate_k: 50
      bm25: {k1: 0.9, b: 0.4}
      profile: default   # a built-in profile name or a path to a profile file

Unknown keys are refused so a typo cannot silently fall back to a default. The manifest's
`config` holds the canonical form below (no credentials, no paths); `config_hash` digests it.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import yaml

from rag_harness_service.core.config import Settings
from rag_harness_service.domain_profile.schema import LoadedProfile
from rag_harness_service.evals.schemas import K_VALUES
from rag_harness_service.gateway.embeddings import EmbeddingSpec, embedding_identity
from rag_harness_service.retrieval.config import RetrievalConfig

_TOP_KEYS: Final = {
    "name",
    "top_k",
    "depth_chunks",
    "depth_docs",
    "seed",
    "embedding",
    "retrieval",
}
_RETRIEVAL_KEYS: Final = {
    "dense",
    "lexical",
    "identifier",
    "rrf_k",
    "candidate_k",
    "bm25",
    "profile",
}
_BM25_KEYS: Final = {"k1", "b"}
DEFAULT_PROFILE: Final = "default"
# What `--set` may change: the tuning knobs only. Legs and profile change what is measured, so
# they belong in a config file of their own.
OVERRIDABLE: Final = {
    "retrieval.rrf_k": ("rrf_k",),
    "retrieval.candidate_k": ("candidate_k",),
    "retrieval.bm25.k1": ("bm25", "k1"),
    "retrieval.bm25.b": ("bm25", "b"),
}
_EMBEDDING_KEYS: Final = {"alias", "dimensions", "query_prefix", "document_prefix"}


class RunConfigError(ValueError):
    """The run config file is unusable; the message names the key."""


@dataclass(frozen=True, slots=True)
class RetrievalSpec:
    """The `retrieval:` section: the pipeline configuration and the profile that built the index."""

    config: RetrievalConfig
    profile: str = DEFAULT_PROFILE


@dataclass(frozen=True, slots=True)
class RunConfig:
    name: str
    top_k: int
    depth_chunks: int
    depth_docs: int
    seed: int
    embedding: EmbeddingSpec
    retrieval: RetrievalSpec | None = None  # None: dense-only retrieval
    overrides: Mapping[str, Any] = field(default_factory=dict)  # `--set` values, recorded


def _integer(raw: Mapping[str, Any], key: str, *, minimum: int, default: int | None = None) -> int:
    value = raw.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise RunConfigError(f"{key} must be an integer >= {minimum}")
    return value


def _number(value: object, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise RunConfigError(f"{key} must be a number")
    return float(value)


def _parse_retrieval(raw: object) -> RetrievalSpec:
    if not isinstance(raw, dict):
        raise RunConfigError("retrieval must be a mapping")
    unknown = sorted(set(raw) - _RETRIEVAL_KEYS)
    if unknown:
        raise RunConfigError(f"unknown retrieval keys: {unknown}")
    defaults = RetrievalConfig()
    legs = {}
    for leg in ("dense", "lexical", "identifier"):
        value = raw.get(leg, getattr(defaults, leg))
        if not isinstance(value, bool):
            raise RunConfigError(f"retrieval.{leg} must be true or false")
        legs[leg] = value
    bm25 = raw.get("bm25", {})
    if not isinstance(bm25, dict):
        raise RunConfigError("retrieval.bm25 must be a mapping")
    unknown = sorted(set(bm25) - _BM25_KEYS)
    if unknown:
        raise RunConfigError(f"unknown retrieval.bm25 keys: {unknown}")
    ints = {}
    for key in ("rrf_k", "candidate_k"):
        value = raw.get(key, getattr(defaults, key))
        if isinstance(value, bool) or not isinstance(value, int):
            raise RunConfigError(f"retrieval.{key} must be an integer")
        ints[key] = value
    profile = raw.get("profile", DEFAULT_PROFILE)
    if not isinstance(profile, str) or not profile.strip():
        raise RunConfigError("retrieval.profile must be a non-empty string")
    try:
        config = RetrievalConfig(
            **legs,
            **ints,
            bm25_k1=_number(bm25.get("k1", defaults.bm25_k1), "retrieval.bm25.k1"),
            bm25_b=_number(bm25.get("b", defaults.bm25_b), "retrieval.bm25.b"),
        )
    except ValueError as error:
        raise RunConfigError(f"retrieval: {error}") from None
    return RetrievalSpec(config=config, profile=profile)


def apply_overrides(raw: object, assignments: Sequence[str]) -> tuple[object, dict[str, Any]]:
    """Apply `--set retrieval.rrf_k=20` style assignments to the raw config; returns the new raw
    config and the overrides as recorded. Only the tuning knobs in `OVERRIDABLE` may be set, and
    only when the file already has a `retrieval:` section; the values go through the normal
    validation afterwards."""
    if not assignments:
        return raw, {}
    if not isinstance(raw, dict) or not isinstance(raw.get("retrieval"), dict):
        raise RunConfigError("--set needs a run config with a retrieval section")
    updated: dict[str, Any] = {**raw, "retrieval": {**raw["retrieval"]}}
    recorded: dict[str, Any] = {}
    for assignment in assignments:
        key, separator, text = assignment.partition("=")
        if not separator or key not in OVERRIDABLE:
            raise RunConfigError(
                f"cannot --set {assignment!r}: use KEY=VALUE with KEY one of {sorted(OVERRIDABLE)}"
            )
        try:
            value = yaml.safe_load(text)
        except yaml.YAMLError:
            raise RunConfigError(f"--set {key}: the value is not valid YAML") from None
        *parents, leaf = OVERRIDABLE[key]
        node = updated["retrieval"]
        for part in parents:
            node[part] = dict(node.get(part) or {})
            node = node[part]
        node[leaf] = value
        recorded[key] = value
    return updated, dict(sorted(recorded.items()))


def parse_run_config(raw: object, *, overrides: Mapping[str, Any] | None = None) -> RunConfig:
    if not isinstance(raw, dict):
        raise RunConfigError("the run config must be a mapping")
    unknown = sorted(set(raw) - _TOP_KEYS)
    if unknown:
        raise RunConfigError(f"unknown run config keys: {unknown}")
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise RunConfigError("name must be a non-empty string")
    embedding = raw.get("embedding")
    if not isinstance(embedding, dict):
        raise RunConfigError("embedding must be a mapping with at least an alias")
    unknown = sorted(set(embedding) - _EMBEDDING_KEYS)
    if unknown:
        raise RunConfigError(f"unknown embedding keys: {unknown}")
    alias = embedding.get("alias")
    if not isinstance(alias, str) or not alias.strip():
        raise RunConfigError("embedding.alias must be a non-empty string")
    dimensions = embedding.get("dimensions")
    if dimensions is not None and (
        isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions < 1
    ):
        raise RunConfigError("embedding.dimensions must be a positive integer")
    prefixes = {k: embedding.get(k, "") for k in ("query_prefix", "document_prefix")}
    if not all(isinstance(p, str) for p in prefixes.values()):
        raise RunConfigError("embedding prefixes must be strings")
    config = RunConfig(
        name=name,
        top_k=_integer(raw, "top_k", minimum=1),
        depth_chunks=_integer(raw, "depth_chunks", minimum=1, default=200),
        depth_docs=_integer(raw, "depth_docs", minimum=1, default=100),
        seed=_integer(raw, "seed", minimum=0),
        embedding=EmbeddingSpec(
            alias=alias,
            dimensions=dimensions,
            query_prefix=prefixes["query_prefix"],
            document_prefix=prefixes["document_prefix"],
        ),
        retrieval=_parse_retrieval(raw["retrieval"]) if "retrieval" in raw else None,
        overrides=dict(overrides or {}),
    )
    if config.top_k > config.depth_docs or config.depth_docs > config.depth_chunks:
        raise RunConfigError("need top_k <= depth_docs <= depth_chunks")
    return config


def load_run_config(path: Path, set_values: Sequence[str] = ()) -> RunConfig:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        kind = type(error).__name__
        raise RunConfigError(f"cannot read run config {path.name}: {kind}") from None
    raw, recorded = apply_overrides(raw, set_values)
    return parse_run_config(raw, overrides=recorded)


def settings_for(settings: Settings, config: RunConfig) -> Settings:
    """The settings the run executes under: the environment's, with the config's embedding spec.

    A config without a `retrieval:` section measures dense-only retrieval over a profile-less
    index, so the service's own retrieval (answer mode) must not run the lexical leg there: it
    needs a loaded profile and postings that index does not have.
    """
    spec = config.embedding
    return settings.model_copy(
        update={
            "retrieval_lexical_enabled": settings.retrieval_lexical_enabled
            and config.retrieval is not None,
            "embedding_alias": spec.alias,
            "embedding_dimensions": spec.dimensions,
            "embedding_query_prefix": spec.query_prefix,
            "embedding_document_prefix": spec.document_prefix,
        }
    )


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _retrieval_record(config: RunConfig) -> dict[str, Any]:
    if config.retrieval is None:  # byte-identical to what every earlier dense run recorded
        return {"mode": "dense", "top_k": config.top_k}
    pipeline = config.retrieval.config
    return {
        "mode": "+".join(pipeline.legs),
        "legs": list(pipeline.legs),
        "top_k": config.top_k,
        **pipeline.canonical(),
    }


def _profile_record(profile: LoadedProfile) -> dict[str, Any]:
    """The profile as a manifest records it: no absolute path, only what changes the index."""
    source = profile.source if profile.source.startswith("builtin:") else Path(profile.source).name
    return {
        "name": profile.profile.name,
        "version": profile.profile.version,
        "source": source,
        "checksum": profile.checksum,
        "analyzer_version": profile.analyzer_version,
        "chunker_version": profile.chunker_version,
    }


def canonical_config(
    config: RunConfig,
    settings: Settings,
    profile: LoadedProfile | None = None,
    *,
    limit: int | None = None,
    decision_split_overrides: bool = False,
) -> dict[str, Any]:
    """What the manifest records. Everything that changes a result is in here, so two runs with the
    same `config_hash` are comparable. A run without a `retrieval:` section records exactly the
    dense-only form it always did; `profile`, `overrides`, `limit` and the decision-split flag
    appear only when set."""
    spec = config.embedding
    extra: dict[str, Any] = {}
    if profile is not None:
        extra["profile"] = _profile_record(profile)
    if config.overrides:
        extra["overrides"] = dict(config.overrides)
    if limit is not None:  # a partial run is not comparable to a full one
        extra["limit"] = limit
    if decision_split_overrides:  # tuning knobs set on the decision split: visible, not refused
        extra["overrides_on_decision_split"] = True
    return {
        **extra,
        "retrieval": _retrieval_record(config),
        "embedding": {
            "alias": spec.alias,
            "dimensions": spec.dimensions,
            "identity": embedding_identity(spec),
            "query_prefix_sha": _sha(spec.query_prefix),
            "document_prefix_sha": _sha(spec.document_prefix),
        },
        "chunking": {"size": settings.chunk_size, "overlap": settings.chunk_overlap},
        "depth": {"chunks": config.depth_chunks, "docs": config.depth_docs},
        "k_values": list(K_VALUES),
    }


def digest(data: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
