"""Feedback intake. A correction becomes a pending-review candidate and goes no further; the human
review step (CandidateReviewService) is the only way one reaches the eval dataset."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from rag_harness_service.authz.actions import Action
from rag_harness_service.authz.engine import PolicyEngine
from rag_harness_service.core.exceptions import ConflictError, unavailable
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
from rag_harness_service.services.provenance import SourceAuthority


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
            raise unavailable("trace", request.trace_id)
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

    What a reviewer may DO comes from the policy engine (`feedback.review.list` / `.decide`); what
    they may SEE comes from the current visibility of every document the candidate's thread had
    cited up to that answer (traces of the same user and thread at or before it). The trace's own
    `max_classification` is informational and never decides. A candidate with any unreadable or
    deleted source is omitted from the list and answers 404 on review; one whose trace is gone is
    omitted from the list and answers 409 on review."""

    def __init__(
        self,
        *,
        policy: PolicyEngine,
        authority: SourceAuthority,
        traces: TraceRepository,
        feedback: FeedbackRepository,
    ) -> None:
        self._policy = policy
        self._authority = authority
        self._traces = traces
        self._feedback = feedback

    async def _readable_trace(
        self, reviewer: Identity, trace: TraceRecord | None
    ) -> TraceRecord | None:
        """The trace when it exists and every source of its thread, through it, is readable now;
        None otherwise (a missing trace cannot be judged: fail closed)."""
        if trace is None:
            return None
        sources = await self._traces.thread_source_doc_ids(
            trace.tenant_id, trace.user_id, trace.thread_id, through=trace.trace_id
        )
        if await self._authority.unreadable(reviewer, sources):
            return None
        return trace

    async def list_pending(self, reviewer: Identity, *, limit: int = 50) -> list[ReviewCandidate]:
        self._policy.require(reviewer, Action.FEEDBACK_REVIEW_LIST)
        if limit < 1:
            return []
        pending = await self._feedback.list_for_tenant(
            reviewer.tenant_id, candidate_state=FeedbackCandidateState.PENDING_REVIEW
        )
        candidates: list[ReviewCandidate] = []
        for record in pending:
            trace = await self._readable_trace(
                reviewer, await self._traces.get(reviewer.tenant_id, record.trace_id)
            )
            if trace is None:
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
        self._policy.require(reviewer, Action.FEEDBACK_REVIEW_DECIDE)
        record = await self._feedback.get(reviewer.tenant_id, feedback_id)
        if record is None:
            raise unavailable("feedback", feedback_id)
        stored = await self._traces.get(reviewer.tenant_id, record.trace_id)
        if stored is None:
            raise ConflictError("the trace behind this feedback is gone; it cannot be reviewed")
        trace = await self._readable_trace(reviewer, stored)
        if trace is None:
            # Same answer as "absent": no existence oracle for classified material.
            raise unavailable("feedback", feedback_id)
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
