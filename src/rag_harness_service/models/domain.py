"""Domain records shared by repositories, harness and schemas.

State-facing types are JSON-primitive."""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Final, Literal, TypedDict

from rag_harness_service.core.security.identity import Classification

DOC_ID_RE: Final = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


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


class RetrievedChunk(TypedDict):
    chunk_id: str
    doc_id: str
    text: str  # already PII-redacted
    score: float
    classification: str


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    tenant_id: str
    doc_id: str
    chunk_id: str  # f"{doc_id}#{index:05d}"
    text: str
    embedding: tuple[float, ...]
    classification: Classification
    metadata: Mapping[str, str] = field(default_factory=dict)
    # ModelRoute.model_id that produced `embedding`. Required (keyword-only, no default) so no
    # call site can forget it; search only compares vectors of the same model AND dimension.
    embedding_model: str = field(kw_only=True)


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


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk: ChunkRecord
    score: float

    def to_retrieved(self) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=self.chunk.chunk_id,
            doc_id=self.chunk.doc_id,
            text=self.chunk.text,
            score=float(self.score),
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
