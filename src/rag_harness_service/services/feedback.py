"""Feedback intake. A correction becomes a pending-review candidate and goes no further."""

from datetime import UTC, datetime
from uuid import uuid4

from rag_harness_service.core.exceptions import TraceNotFoundError
from rag_harness_service.core.security.identity import Identity
from rag_harness_service.models.domain import FeedbackCandidateState, FeedbackRecord
from rag_harness_service.repositories.base import FeedbackRepository, TraceRepository
from rag_harness_service.schemas.feedback import FeedbackRequest, FeedbackResponse


class FeedbackService:
    """Deliberately has no EvalDatasetRepository: promotion to the eval set is a phase 2
    human review step, and not holding the repository makes a straight-to-eval write
    impossible from here."""

    def __init__(self, traces: TraceRepository, feedback: FeedbackRepository) -> None:
        self._traces = traces
        self._feedback = feedback

    async def submit(self, identity: Identity, request: FeedbackRequest) -> FeedbackResponse:
        trace = await self._traces.get(identity.tenant_id, request.trace_id)
        if trace is None or trace.user_id != identity.user_id:
            # Same answer for "does not exist", "belongs to another tenant" and "belongs to
            # another user" (threads and traces are per-(tenant, user)); no existence oracle.
            raise TraceNotFoundError("trace not found")
        candidate_state = (
            FeedbackCandidateState.PENDING_REVIEW if request.corrected_answer is not None else None
        )
        record = FeedbackRecord(
            feedback_id=uuid4().hex,
            tenant_id=identity.tenant_id,
            user_id=identity.user_id,
            trace_id=trace.trace_id,
            rating=request.rating,
            comment=request.comment,
            corrected_answer=request.corrected_answer,
            candidate_state=candidate_state,
            created_at=datetime.now(UTC),
        )
        await self._feedback.add(record)
        return FeedbackResponse(
            feedback_id=record.feedback_id,
            trace_id=record.trace_id,
            candidate_state=record.candidate_state,
        )
