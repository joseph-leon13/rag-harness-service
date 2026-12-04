"""Feedback intake. A correction becomes a pending-review candidate and goes no further; the human
review step (CandidateReviewService) is the only way one reaches the eval dataset."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from rag_harness_service.core.config import Settings
from rag_harness_service.core.exceptions import (
    AuthorizationError,
    ConflictError,
    FeedbackNotFoundError,
    TraceNotFoundError,
)
from rag_harness_service.core.safety import redact_pii
from rag_harness_service.core.security.identity import Identity
from rag_harness_service.models.domain import (
    EvalExample,
    FeedbackCandidateState,
    FeedbackRecord,
    TraceRecord,
)
from rag_harness_service.repositories.base import FeedbackRepository, TraceRepository
from rag_harness_service.schemas.feedback import FeedbackRequest, FeedbackResponse


@dataclass(frozen=True, slots=True)
class ReviewCandidate:
    """A pending-review feedback record joined with the trace it corrects."""

    feedback_id: str
    trace_id: str
    rating: Literal["up", "down"]
    comment: str | None
    corrected_answer: str | None
    question: str
    answer: str
    created_at: datetime


def _redacted(text: str | None) -> str | None:
    return None if text is None else redact_pii(text).text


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
            # Redacted BEFORE storage: feedback lives at rest, and a correction can become the
            # reference answer of an eval example.
            comment=_redacted(request.comment),
            corrected_answer=_redacted(request.corrected_answer),
            candidate_state=candidate_state,
            created_at=datetime.now(UTC),
        )
        await self._feedback.add(record)
        return FeedbackResponse(
            feedback_id=record.feedback_id,
            trace_id=record.trace_id,
            candidate_state=record.candidate_state,
        )


class CandidateReviewService:
    """The human review step: the only path that can promote a correction into the eval dataset.

    Reviewers hold the admin role and act inside their own tenant only (the tenant always comes
    from the reviewer's identity). A candidate is visible only if the reviewer may read the
    classification of the trace it corrects; anything else answers as "not found"."""

    def __init__(
        self, *, settings: Settings, traces: TraceRepository, feedback: FeedbackRepository
    ) -> None:
        self._settings = settings
        self._traces = traces
        self._feedback = feedback

    def _require_reviewer(self, reviewer: Identity) -> None:
        if not reviewer.has_role(self._settings.admin_role):
            raise AuthorizationError("admin role required to review feedback candidates")

    @staticmethod
    def _readable(reviewer: Identity, trace: TraceRecord) -> bool:
        return trace.max_classification is None or reviewer.can_access(trace.max_classification)

    async def list_pending(self, reviewer: Identity, *, limit: int = 50) -> list[ReviewCandidate]:
        self._require_reviewer(reviewer)
        if limit < 1:
            return []
        pending = await self._feedback.list_for_tenant(
            reviewer.tenant_id, candidate_state=FeedbackCandidateState.PENDING_REVIEW
        )
        candidates: list[ReviewCandidate] = []
        for record in pending:
            trace = await self._traces.get(reviewer.tenant_id, record.trace_id)
            # A missing trace cannot be classified, so it is not offered for review (fail closed).
            if trace is None or not self._readable(reviewer, trace):
                continue
            candidates.append(
                ReviewCandidate(
                    feedback_id=record.feedback_id,
                    trace_id=record.trace_id,
                    rating=record.rating,
                    comment=record.comment,
                    corrected_answer=record.corrected_answer,
                    question=trace.effective_question,
                    answer=trace.answer,
                    created_at=record.created_at,
                )
            )
            if len(candidates) >= limit:
                break
        return candidates

    async def review(
        self,
        reviewer: Identity,
        feedback_id: str,
        *,
        approve: bool,
        relevant_doc_ids: Sequence[str] | None = None,
    ) -> tuple[FeedbackRecord, str | None]:
        """Returns (resolved record, eval example id or None when rejected)."""
        self._require_reviewer(reviewer)
        record = await self._feedback.get(reviewer.tenant_id, feedback_id)
        if record is None:
            raise FeedbackNotFoundError("feedback not found")
        trace = await self._traces.get(reviewer.tenant_id, record.trace_id)
        if trace is None:
            raise ConflictError("the trace behind this feedback is gone; it cannot be reviewed")
        if not self._readable(reviewer, trace):
            # Same answer as "absent": no existence oracle for classified material.
            raise FeedbackNotFoundError("feedback not found")
        if not approve:
            resolved = await self._feedback.resolve_candidate(
                reviewer.tenant_id,
                feedback_id,
                decision=FeedbackCandidateState.REJECTED,
                reviewer_id=reviewer.user_id,
                example=None,
            )
            return resolved, None
        example = EvalExample(
            example_id=uuid4().hex,
            tenant_id=reviewer.tenant_id,
            question=trace.effective_question,
            relevant_doc_ids=tuple(relevant_doc_ids or trace.retrieved_doc_ids),
            reference_answer=record.corrected_answer,
            source_feedback_id=feedback_id,
        )
        resolved = await self._feedback.resolve_candidate(
            reviewer.tenant_id,
            feedback_id,
            decision=FeedbackCandidateState.APPROVED,
            reviewer_id=reviewer.user_id,
            example=example,
        )
        return resolved, example.example_id
