"""Feedback schemas."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from rag_harness_service.core.text import StorableText
from rag_harness_service.models.domain import DOC_ID_RE, FeedbackCandidateState


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trace_id: StorableText = Field(min_length=1, max_length=64)
    rating: Literal["up", "down"]
    comment: StorableText | None = Field(default=None, max_length=2000)
    corrected_answer: StorableText | None = Field(default=None, min_length=1, max_length=8000)


class FeedbackResponse(BaseModel):
    feedback_id: str
    trace_id: str
    candidate_state: FeedbackCandidateState | None


class CandidateItem(BaseModel):
    feedback_id: str
    trace_id: str
    rating: Literal["up", "down"]
    comment: str | None
    corrected_answer: str | None
    question: str
    answer: str
    created_at: datetime


class CandidatesResponse(BaseModel):
    candidates: list[CandidateItem]


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["approve", "reject"]
    relevant_doc_ids: list[Annotated[str, StringConstraints(pattern=DOC_ID_RE.pattern)]] | None = (
        Field(default=None, max_length=50)
    )


class ReviewResponse(BaseModel):
    feedback_id: str
    candidate_state: FeedbackCandidateState
    eval_example_id: str | None
