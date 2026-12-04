"""RAG query, resume, rewind and ingestion schemas."""

from datetime import datetime
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictBool, StringConstraints

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.core.text import StorableText, reject_nul
from rag_harness_service.models.domain import JobStatus, TurnStatus

ThreadId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
Question = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=4000),
    AfterValidator(reject_nul),
]


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Question
    thread_id: ThreadId | None = None  # None -> uuid4().hex
    model_alias: StorableText | None = Field(
        default=None, max_length=64
    )  # None -> CHAT_ALIAS_SYNTHESIS
    skill: StorableText | None = Field(default=None, max_length=64)


class QueryResponse(BaseModel):
    thread_id: str  # external id, never prefixed
    trace_id: str | None
    status: TurnStatus
    answer: str | None
    citations: list[str] = Field(default_factory=list)
    unknown_citations: list[str] = Field(default_factory=list)
    citations_verified: bool | None = None  # None when there is no answer
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    confidence: float | None = None
    execution_modes: list[str] = Field(default_factory=list)
    interrupt: dict[str, Any] | None = None  # ApprovalPayload when status=awaiting_approval


class ResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approved: StrictBool
    edited_question: Question | None = None


class RewindRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    checkpoint_id: StorableText = Field(min_length=1, max_length=128)
    question: Question | None = None  # None = replay; set = fork with a new turn


class CheckpointSummary(BaseModel):
    checkpoint_id: str
    parent_checkpoint_id: str | None
    created_at: str | None
    step: int | None
    next_nodes: list[str]
    question: str | None
    status: str | None


class CheckpointListResponse(BaseModel):
    thread_id: str
    checkpoints: list[CheckpointSummary]


class IngestAccepted(BaseModel):
    job_id: str
    doc_id: str
    status: JobStatus


class IngestJobResponse(BaseModel):
    job_id: str
    doc_id: str
    source_name: str
    classification: Classification
    status: JobStatus
    error: str | None
    chunk_count: int | None
    created_at: datetime
    updated_at: datetime
