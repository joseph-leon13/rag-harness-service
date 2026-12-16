"""Resolved, immutable retrieval configuration: the ONE input that decides which stages run."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Final, Literal

from rag_harness_service.core.config import Settings
from rag_harness_service.core.flags import FlagName

RETRIEVAL_CONFIG_VERSION: Final = 1


def canonical_json(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    dense: bool = True
    lexical: bool = False
    identifier: bool = False
    candidate_k: int = 50
    rrf_k: int = 60
    bm25_k1: float = 0.9
    bm25_b: float = 0.4
    rerank: Literal["none"] = "none"
    near_duplicate_cosine: float | None = None
    max_chunks_per_doc: int | None = None
    mmr_lambda: float | None = None
    collapse_parents: bool = True

    def __post_init__(self) -> None:
        if not (self.dense or self.lexical or self.identifier):
            raise ValueError("at least one candidate leg must be enabled")
        if not 1 <= self.candidate_k <= 1000 or not 1 <= self.rrf_k <= 1000:
            raise ValueError("candidate_k and rrf_k must be 1..1000")
        if not 0.0 <= self.bm25_k1 <= 10.0 or not 0.0 <= self.bm25_b <= 1.0:
            raise ValueError("bm25 k1 must be 0..10 and b 0..1")
        if self.near_duplicate_cosine is not None and not 0.5 <= self.near_duplicate_cosine <= 1.0:
            raise ValueError("near_duplicate_cosine must be 0.5..1")
        if self.max_chunks_per_doc is not None and self.max_chunks_per_doc < 1:
            raise ValueError("max_chunks_per_doc must be >= 1")
        if self.mmr_lambda is not None and not 0.0 <= self.mmr_lambda <= 1.0:
            raise ValueError("mmr_lambda must be 0..1")

    @property
    def legs(self) -> tuple[str, ...]:
        return tuple(
            name
            for name, enabled in (
                ("dense", self.dense),
                ("lexical", self.lexical),
                ("identifier", self.identifier),
            )
            if enabled
        )

    def canonical(self) -> dict[str, Any]:
        return {"version": RETRIEVAL_CONFIG_VERSION, **asdict(self)}


BASELINE_DENSE: Final = RetrievalConfig()
RETRIEVAL_FLAGS: Final = (
    FlagName.RETRIEVAL_LEXICAL,
    FlagName.RETRIEVAL_IDENTIFIER,
    FlagName.RETRIEVAL_DIVERSITY,
)


def resolve_retrieval_config(settings: Settings, flags: Mapping[FlagName, bool]) -> RetrievalConfig:
    """Settings say what is ON; a runtime flag can only turn a stage OFF. Dense has no flag.
    A flag missing from `flags` counts as enabled (the default), so only an explicit False turns
    a stage off."""
    diversity = flags.get(FlagName.RETRIEVAL_DIVERSITY, True)
    lexical = settings.retrieval_lexical_enabled and flags.get(FlagName.RETRIEVAL_LEXICAL, True)
    identifier = settings.retrieval_identifier_enabled and flags.get(
        FlagName.RETRIEVAL_IDENTIFIER, True
    )
    # With only the dense leg there is nothing to fuse, so the fusion and BM25 settings are inert;
    # they take the baseline values so turning the extra legs off (setting or flag) is exactly the
    # dense-only configuration: same candidate depth, same recorded config hash.
    fused = lexical or identifier
    return RetrievalConfig(
        dense=True,
        lexical=lexical,
        identifier=identifier,
        candidate_k=settings.retrieval_candidate_k if fused else BASELINE_DENSE.candidate_k,
        rrf_k=settings.retrieval_rrf_k if fused else BASELINE_DENSE.rrf_k,
        bm25_k1=settings.retrieval_bm25_k1 if fused else BASELINE_DENSE.bm25_k1,
        bm25_b=settings.retrieval_bm25_b if fused else BASELINE_DENSE.bm25_b,
        near_duplicate_cosine=settings.retrieval_near_duplicate_cosine if diversity else None,
        max_chunks_per_doc=settings.retrieval_max_chunks_per_doc if diversity else None,
        mmr_lambda=settings.retrieval_mmr_lambda if diversity else None,
    )
