"""Feedback schemas."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from rag_harness_service.models.domain import FeedbackCandidateState


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trace_id: str = Field(min_length=1, max_length=64)
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=2000)
    corrected_answer: str | None = Field(default=None, min_length=1, max_length=8000)


class FeedbackResponse(BaseModel):
    feedback_id: str
    trace_id: str
    candidate_state: FeedbackCandidateState | None
