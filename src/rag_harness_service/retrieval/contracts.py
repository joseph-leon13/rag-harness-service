"""Typed contracts of the retrieval pipeline. retrieval/pipeline.py is the ONLY orchestrator and
the ONLY place stage timings are taken; stages never call each other."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal, Protocol

from rag_harness_service.authz.scope import VisibilityScope
from rag_harness_service.models.domain import (
    ChunkRecord,
    IdentifierOccurrence,
    LexicalTerm,
    RetrievedChunk,
)
from rag_harness_service.retrieval.config import RetrievalConfig

LegName = Literal["dense", "lexical", "identifier"]
STAGE_ORDER: Final = (
    "query",
    "dense",
    "lexical",
    "identifier",
    "fusion",
    "verify",
    "rerank",
    "diversity",
    "assembly",
)


@dataclass(frozen=True, slots=True)
class RetrievalRequest:
    tenant_id: str
    scope: VisibilityScope  # minted by PolicyEngine.scope_for; the only visibility rule a leg sees
    question: str  # already PII-redacted by the caller
    top_k: int
    config: RetrievalConfig
    capture: bool = False  # eval only: record ordered chunk ids per stage
    strict: bool = False  # eval only: an optional-leg failure raises instead of degrading

    def __post_init__(self) -> None:
        if self.scope.tenant_id != self.tenant_id:
            raise ValueError("the visibility scope belongs to another tenant")


@dataclass(frozen=True, slots=True)
class ProcessedQuery:
    text: str  # NFKC + whitespace-collapsed question
    embedding: tuple[float, ...]  # query prefix applied by the gateway
    embedding_model: str  # embedding_identity(route)
    lexical_terms: tuple[LexicalTerm, ...]  # dedup by key; synonym groups expanded
    identifiers: tuple[str, ...]  # normalized identifier values in the query
    analyzer_version: str | None  # None: no profile (lexical/identifier cannot run)


@dataclass(frozen=True, slots=True)
class Candidate:
    chunk: ChunkRecord  # classification = the document's, as the leg read it
    dense_score: float  # cosine to the query; every leg computes it for its rows
    leg_ranks: Mapping[str, int]  # leg -> 1-based rank in that leg
    leg_scores: Mapping[str, float]  # leg -> native score
    fused_score: float | None = None

    @property
    def key(self) -> tuple[str, str]:
        return (self.chunk.doc_id, self.chunk.chunk_id)


@dataclass(frozen=True, slots=True)
class StageTrace:
    stage: str
    duration_ms: float
    n_in: int
    n_out: int
    skipped: bool = False
    error: str | None = None  # exception TYPE name only, never a message
    dropped: Mapping[str, int] = field(default_factory=dict)
    captured: tuple[str, ...] | None = None  # capture mode only; never leaves the process


@dataclass(frozen=True, slots=True)
class RetrievalDiagnostics:
    config_hash: str
    total_ms: float
    stages: tuple[StageTrace, ...]
    stale_embedding_chunks: int = 0
    stale_analyzer_chunks: int = 0
    degraded_legs: tuple[str, ...] = ()
    permission_violations: int = 0

    def to_public(self) -> dict[str, Any]:
        """Lists/dicts/str/int/float/bool ONLY (strict-msgpack checkpoint, trace jsonb, API).
        Never includes `captured` or any chunk or query text. `permission_violations` and each
        stage's `dropped` counts stay internal (a log line and a metric): a response that counted
        hidden candidates would confirm one if a leg ever leaked."""
        return {
            "config_hash": self.config_hash,
            "total_ms": round(self.total_ms, 3),
            "stages": [
                {
                    "stage": trace.stage,
                    "duration_ms": round(trace.duration_ms, 3),
                    "n_in": trace.n_in,
                    "n_out": trace.n_out,
                    "skipped": trace.skipped,
                    "error": trace.error,
                }
                for trace in self.stages
            ],
            "stale_embedding_chunks": self.stale_embedding_chunks,
            "stale_analyzer_chunks": self.stale_analyzer_chunks,
            "degraded_legs": list(self.degraded_legs),
        }


@dataclass(frozen=True, slots=True)
class RetrievalOutcome:
    chunks: list[RetrievedChunk]
    confidence: float  # max dense_score over chunks; 0.0 if none
    diagnostics: RetrievalDiagnostics


@dataclass(frozen=True, slots=True)
class FilterResult:
    kept: list[Candidate]
    dropped: Mapping[str, int]


class QueryProcessor(Protocol):
    async def process(self, request: RetrievalRequest) -> ProcessedQuery: ...


class CandidateGenerator(Protocol):
    # MUST filter tenant + visibility scope + (model, dim) [+ analyzer_version] INSIDE the query.
    name: LegName

    async def generate(
        self, request: RetrievalRequest, query: ProcessedQuery, *, limit: int
    ) -> list[Candidate]: ...


class Fuser(Protocol):
    # one leg: pass-through in leg order (fused_score None); several: unweighted RRF
    # sum 1/(rrf_k + rank); ties by (chunk_id, doc_id) ascending.
    def fuse(self, legs: Mapping[str, Sequence[Candidate]], *, rrf_k: int) -> list[Candidate]: ...


class CandidateFilter(Protocol):
    name: str

    def apply(self, request: RetrievalRequest, candidates: Sequence[Candidate]) -> FilterResult: ...


class Reranker(Protocol):
    name: str
    version: str

    async def rerank(
        self, request: RetrievalRequest, query: ProcessedQuery, candidates: Sequence[Candidate]
    ) -> list[Candidate]: ...


class ContextAssembler(Protocol):
    # the ONLY constructor of RetrievedChunk and ONLY caller of redact_pii in retrieval/
    async def assemble(
        self, request: RetrievalRequest, candidates: Sequence[Candidate]
    ) -> list[RetrievedChunk]: ...


class TextAnalyzer(Protocol):
    @property
    def version(self) -> str: ...

    def tokens(self, text: str) -> list[str]: ...

    def term_frequencies(self, text: str) -> tuple[dict[str, int], int]: ...  # (tf, length)

    def identifiers(self, text: str) -> tuple[IdentifierOccurrence, ...]: ...

    def query_terms(self, text: str) -> tuple[LexicalTerm, ...]: ...

    def query_identifiers(self, text: str) -> tuple[str, ...]: ...
