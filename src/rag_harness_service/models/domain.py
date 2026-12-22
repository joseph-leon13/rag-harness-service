"""Domain records shared by repositories, harness and schemas.

State-facing types are JSON-primitive."""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any, Final, Literal, NotRequired, TypedDict

from rag_harness_service.core.security.identity import Classification

DOC_ID_RE: Final = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
PARENT_ID_RE: Final = re.compile(r"^[A-Za-z0-9._#-]{1,160}$")


class TurnStatus(StrEnum):
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    ANSWERED = "answered"
    DECLINED = "declined"


class ExecutionMode(StrEnum):
    PII_REDACTED = "pii_redacted"
    HISTORY_COMPACTED = "history_compacted"
    RETRIEVAL = "retrieval"
    RETRIEVAL_EMPTY = "retrieval_empty"
    HITL_REVIEW = "hitl_review"
    HITL_EDITED_QUESTION = "hitl_edited_question"
    HITL_DECLINED = "hitl_declined"
    INSUFFICIENT_CONTEXT = "insufficient_context"
    SYNTHESIS = "synthesis"
    SKILL = "skill"
    EVAL = "eval"
    RETRIEVAL_STALE_EMBEDDINGS = "retrieval_stale_embeddings"
    RETRIEVAL_HYBRID = "retrieval_hybrid"  # more than one candidate leg ran
    RETRIEVAL_STALE_ANALYZER = "retrieval_stale_analyzer"  # readable chunks indexed by another one
    RETRIEVAL_DEGRADED = "retrieval_degraded"  # an optional leg failed; served without it


class RetrievedChunk(TypedDict):
    chunk_id: str
    doc_id: str
    text: str  # already PII-redacted; for a table row: the parent block text
    score: float  # DENSE COSINE (meaning unchanged: the HITL confidence input)
    classification: str
    fused_score: NotRequired[float]
    legs: NotRequired[list[str]]
    parent_id: NotRequired[str]


@dataclass(frozen=True, slots=True)
class LexicalTerm:
    key: str  # group key = min(members)
    members: tuple[str, ...]  # sorted analyzed tokens; more than one only for a synonym group


@dataclass(frozen=True, slots=True)
class IdentifierOccurrence:
    kind: str
    value: str  # normalized per the profile's case rule
    count: int


@dataclass(frozen=True, slots=True)
class ParentBlock:
    parent_id: str  # unique within the document, PARENT_ID_RE
    text: str


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    tenant_id: str
    doc_id: str
    chunk_id: str  # f"{doc_id}#{index:05d}"
    text: str
    embedding: tuple[float, ...]
    classification: Classification
    metadata: Mapping[str, str] = field(default_factory=dict)
    # The embedding identity (gateway/embeddings.embedding_identity) that produced `embedding`.
    # Required (keyword-only, no default) so no call site can forget it; search only compares
    # vectors of the same identity AND dimension.
    embedding_model: str = field(kw_only=True)
    # Lexical index data (Phase 3). Only upserts carry `terms` and `identifiers`; chunks returned
    # by a search have them EMPTY (the stamp and parent_id are kept).
    analyzer_version: str | None = field(default=None, kw_only=True)
    terms: Mapping[str, int] = field(default_factory=dict, kw_only=True)  # token -> tf
    term_count: int | None = field(default=None, kw_only=True)  # == sum(terms.values())
    identifiers: tuple[IdentifierOccurrence, ...] = field(default=(), kw_only=True)
    parent_id: str | None = field(default=None, kw_only=True)
    # Document attributes the visibility policy reads (like `classification`: the document's, as
    # the search read it). None / empty means the document carries no such attribute.
    department: str | None = field(default=None, kw_only=True)
    region: str | None = field(default=None, kw_only=True)
    tags: frozenset[str] = field(default=frozenset(), kw_only=True)


@dataclass(frozen=True, slots=True)
class DocumentInfo:
    """One row per (tenant, doc_id): the ONLY place classification and ownership live."""

    tenant_id: str
    doc_id: str
    owner_user_id: str
    classification: Classification
    source_name: str
    embedding_model: str
    embedding_dim: int
    chunk_count: int
    created_at: datetime
    updated_at: datetime
    analyzer_version: str | None = None  # the analyzer that indexed the chunks' terms
    chunker_version: str | None = None  # recorded, never filtered on
    department: str | None = None  # attribute the visibility policy reads; None: no restriction
    region: str | None = None
    tags: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk: ChunkRecord
    score: float  # the leg's native score (cosine, BM25, or distinct identifiers matched)
    dense_score: float | None = None  # cosine to the query; dense search sets it equal to score

    def to_retrieved(self) -> RetrievedChunk:
        # RetrievedChunk.score is ALWAYS the dense cosine (the HITL confidence input), never a
        # lexical or fused number.
        return RetrievedChunk(
            chunk_id=self.chunk.chunk_id,
            doc_id=self.chunk.doc_id,
            text=self.chunk.text,
            score=float(self.score if self.dense_score is None else self.dense_score),
            classification=self.chunk.classification.value,
        )


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    FAILED = "failed"
    COMPLETED = "completed"


@dataclass(frozen=True, slots=True)
class IngestJob:
    job_id: str
    tenant_id: str
    user_id: str
    doc_id: str
    source_name: str
    classification: Classification
    status: JobStatus
    created_at: datetime
    updated_at: datetime
    error: str | None = None
    chunk_count: int | None = None
    department: str | None = None  # attributes the document will carry once indexed
    region: str | None = None
    tags: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class StoredUpload:
    """The raw bytes of an accepted upload plus a submitter snapshot (migration 0003).

    The snapshot (clearance, roles, the submitter's department, region and tag attributes, and the
    expiry of the token the upload was accepted under) rebuilds the submit Identity for a resumed
    job, since a resumed job has no request; a resume past `authority_expires_at` is refused (None:
    no expiry recorded). `department`, `region` and `tags` are the attributes of the DOCUMENT.
    recovery_count tracks how many times a restarted service has claimed this job to resume it."""

    tenant_id: str
    job_id: str
    content: bytes
    content_type: str | None
    content_sha256: str
    submitter_clearance: Classification
    submitter_roles: frozenset[str]
    recovery_count: int = 0
    department: str | None = None  # attributes the document will carry once indexed
    region: str | None = None
    tags: frozenset[str] = frozenset()
    submitter_departments: frozenset[str] = frozenset()
    submitter_regions: frozenset[str] = frozenset()
    submitter_tags: frozenset[str] = frozenset()
    authority_expires_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class TraceRecord:
    trace_id: str
    tenant_id: str
    user_id: str
    thread_id: str  # external id, never tenant-prefixed
    question: str
    effective_question: str
    retrieved_doc_ids: tuple[str, ...]
    retrieved_chunk_ids: tuple[str, ...]
    answer: str
    model_alias: str
    model_id: str | None
    prompt_version: str
    skill_name: str | None
    skill_version: str | None
    execution_modes: tuple[str, ...]
    citations_verified: bool
    unknown_citations: tuple[str, ...]
    origin: Literal["api", "eval"]
    created_at: datetime
    max_classification: Classification | None = None  # highest classification retrieved
    retrieval_config_hash: str | None = None
    retrieval_diagnostics: Mapping[str, Any] | None = None  # RetrievalDiagnostics.to_public()
    # Every document behind the thread's history at this answer, this turn's included: a turn whose
    # own trace was lost is still accounted for. Empty on traces written before it was recorded.
    source_doc_ids: tuple[str, ...] = ()


class FeedbackCandidateState(StrEnum):
    PENDING_REVIEW = "pending_review"  # the only state reachable in phase 1
    APPROVED = "approved"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class FeedbackRecord:
    feedback_id: str
    tenant_id: str
    user_id: str
    trace_id: str
    rating: Literal["up", "down"]
    comment: str | None
    corrected_answer: str | None
    candidate_state: FeedbackCandidateState | None
    created_at: datetime
    reviewed_by: str | None = None
    reviewed_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class EvalExample:
    example_id: str
    tenant_id: str
    question: str
    relevant_doc_ids: tuple[str, ...]
    reference_answer: str | None
    source_feedback_id: str | None


@dataclass(frozen=True, slots=True)
class Episode:
    tenant_id: str
    user_id: str
    thread_id: str
    trace_id: str
    question: str
    answer: str
    created_at: datetime
