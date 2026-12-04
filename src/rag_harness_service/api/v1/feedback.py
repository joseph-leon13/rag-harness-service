"""Feedback endpoint."""

from typing import Annotated

from fastapi import APIRouter, Depends

from rag_harness_service.api.deps import CurrentIdentity, get_feedback_service, get_identity
from rag_harness_service.schemas.feedback import FeedbackRequest, FeedbackResponse
from rag_harness_service.services.feedback import FeedbackService

router = APIRouter(tags=["feedback"], dependencies=[Depends(get_identity)])


@router.post("/feedback", status_code=201)
async def submit_feedback(
    body: FeedbackRequest,
    identity: CurrentIdentity,
    service: Annotated[FeedbackService, Depends(get_feedback_service)],
) -> FeedbackResponse:
    return await service.submit(identity, body)
