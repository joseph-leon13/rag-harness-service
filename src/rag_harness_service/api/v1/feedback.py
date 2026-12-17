"""Feedback endpoints: submission (any user) and role-gated review of correction candidates."""

from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query

from rag_harness_service.api.deps import (
    get_feedback_service,
    get_identity,
    get_review_service,
    require_action,
)
from rag_harness_service.authz.actions import Action
from rag_harness_service.core.security.identity import Identity
from rag_harness_service.core.text import StorableText
from rag_harness_service.schemas.feedback import (
    CandidateItem,
    CandidatesResponse,
    FeedbackRequest,
    FeedbackResponse,
    ReviewRequest,
    ReviewResponse,
)
from rag_harness_service.services.feedback import CandidateReviewService, FeedbackService

router = APIRouter(tags=["feedback"], dependencies=[Depends(get_identity)])

Submitter = Annotated[Identity, Depends(require_action(Action.FEEDBACK_SUBMIT))]
ReviewLister = Annotated[Identity, Depends(require_action(Action.FEEDBACK_REVIEW_LIST))]
ReviewDecider = Annotated[Identity, Depends(require_action(Action.FEEDBACK_REVIEW_DECIDE))]


@router.post("/feedback", status_code=201)
async def submit_feedback(
    body: FeedbackRequest,
    identity: Submitter,
    service: Annotated[FeedbackService, Depends(get_feedback_service)],
) -> FeedbackResponse:
    return await service.submit(identity, body)


@router.get("/feedback/candidates")
async def list_candidates(
    reviewer: ReviewLister,
    service: Annotated[CandidateReviewService, Depends(get_review_service)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> CandidatesResponse:
    candidates = await service.list_pending(reviewer, limit=limit)
    return CandidatesResponse(
        candidates=[
            CandidateItem(
                feedback_id=c.feedback_id,
                trace_id=c.trace_id,
                rating=c.rating,
                comment=c.comment,
                corrected_answer=c.corrected_answer,
                question=c.question,
                answer=c.answer,
                created_at=c.created_at,
            )
            for c in candidates
        ]
    )


@router.post("/feedback/candidates/{feedback_id}/review")
async def review_candidate(
    feedback_id: Annotated[StorableText, Path(min_length=1, max_length=64)],
    body: ReviewRequest,
    reviewer: ReviewDecider,
    service: Annotated[CandidateReviewService, Depends(get_review_service)],
) -> ReviewResponse:
    record, example_id = await service.review(
        reviewer,
        feedback_id,
        approve=body.decision == "approve",
        relevant_doc_ids=body.relevant_doc_ids,
    )
    assert record.candidate_state is not None  # a resolved candidate always carries its state
    return ReviewResponse(
        feedback_id=record.feedback_id,
        candidate_state=record.candidate_state,
        eval_example_id=example_id,
    )
