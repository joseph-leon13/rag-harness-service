"""The run config file (`benchmarks/configs/*.yaml`) and the canonical config a manifest records.

Today's file describes dense-only retrieval:

    name: baseline_dense
    top_k: 10          # the k a gold document must rank within to count as a hit in its miss tag
    depth_chunks: 200  # chunks requested from retrieval per query
    depth_docs: 100    # documents kept in the ranking the metrics read
    seed: 20260101     # bootstrap seed for the summary intervals
    embedding:         # the alias and the parts of the embedding identity
      alias: embed

Unknown keys are refused so a typo cannot silently fall back to a default. The manifest's
`config` holds the canonical form below (no credentials, no paths); `config_hash` digests it.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import yaml

from rag_harness_service.core.config import Settings
from rag_harness_service.evals.schemas import K_VALUES
from rag_harness_service.gateway.embeddings import EmbeddingSpec, embedding_identity

_TOP_KEYS: Final = {"name", "top_k", "depth_chunks", "depth_docs", "seed", "embedding"}
_EMBEDDING_KEYS: Final = {"alias", "dimensions", "query_prefix", "document_prefix"}


class RunConfigError(ValueError):
    """The run config file is unusable; the message names the key."""


@dataclass(frozen=True, slots=True)
class RunConfig:
    name: str
    top_k: int
    depth_chunks: int
    depth_docs: int
    seed: int
    embedding: EmbeddingSpec


def _integer(raw: Mapping[str, Any], key: str, *, minimum: int, default: int | None = None) -> int:
    value = raw.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise RunConfigError(f"{key} must be an integer >= {minimum}")
    return value


def parse_run_config(raw: object) -> RunConfig:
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
    )
    if config.top_k > config.depth_docs or config.depth_docs > config.depth_chunks:
        raise RunConfigError("need top_k <= depth_docs <= depth_chunks")
    return config


def load_run_config(path: Path) -> RunConfig:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        kind = type(error).__name__
        raise RunConfigError(f"cannot read run config {path.name}: {kind}") from None
    return parse_run_config(raw)


def settings_for(settings: Settings, config: RunConfig) -> Settings:
    """The settings the run executes under: the environment's, with the config's embedding spec."""
    spec = config.embedding
    return settings.model_copy(
        update={
            "embedding_alias": spec.alias,
            "embedding_dimensions": spec.dimensions,
            "embedding_query_prefix": spec.query_prefix,
            "embedding_document_prefix": spec.document_prefix,
        }
    )


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def canonical_config(config: RunConfig, settings: Settings) -> dict[str, Any]:
    """What the manifest records. Everything that changes a result is in here, so two runs with the
    same `config_hash` are comparable."""
    spec = config.embedding
    return {
        "retrieval": {"mode": "dense", "top_k": config.top_k},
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
