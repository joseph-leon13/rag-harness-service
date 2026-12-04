"""Evaluation schemas."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from rag_harness_service.core.text import StorableText
from rag_harness_service.schemas.rag import Question


class EvalSample(BaseModel):
    question: Question
    relevant_doc_ids: list[StorableText] = Field(default_factory=list, max_length=100)
    reference_answer: StorableText | None = Field(default=None, max_length=8000)


class EvalRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # real cap = EVAL_MAX_SAMPLES in service
    samples: list[EvalSample] = Field(min_length=1, max_length=1000)
    mode: Literal["full", "retrieval_only"] = "full"
    top_k: int | None = Field(default=None, ge=1, le=50)
    use_llm_judge: bool = False
    judge_alias: StorableText | None = None


class EvalSampleResult(BaseModel):
    question: str
    thread_id: str | None
    status: str
    retrieved_doc_ids: list[str]
    precision: float
    recall: float | None
    answer: str | None = None
    citations_verified: bool | None = None
    judge_score: float | None = None
    judge_error: str | None = None


class EvalRunResponse(BaseModel):
    run_id: str
    mode: str
    sample_count: int
    mean_precision: float
    mean_recall: float | None
    mean_judge_score: float | None
    judge_alias: str | None
    results: list[EvalSampleResult]
