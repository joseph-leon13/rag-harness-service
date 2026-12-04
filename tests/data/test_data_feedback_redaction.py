"""PII in feedback text is redacted BEFORE storage (feedback is stored at rest and a correction can
become an eval reference answer)."""

from datetime import UTC, datetime

from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.repositories.memory import (
    InMemoryFeedbackRepository,
    InMemoryTraceRepository,
)
from rag_harness_service.schemas.feedback import FeedbackRequest
from rag_harness_service.services.feedback import FeedbackService
from tests.contract.test_contract_records import make_trace

CARD = "4111 1111 1111 1111"  # Luhn-valid test number
IDENTITY = Identity("tenant-a", "user-1", Classification.INTERNAL)


async def rig() -> tuple[FeedbackService, InMemoryFeedbackRepository]:
    traces, feedback = InMemoryTraceRepository(), InMemoryFeedbackRepository()
    await traces.save(make_trace("t1", created_at=datetime(2026, 1, 1, tzinfo=UTC)))
    return FeedbackService(traces, feedback), feedback


async def test_card_and_email_are_redacted_in_comment_and_correction() -> None:
    service, feedback = await rig()
    await service.submit(
        IDENTITY,
        FeedbackRequest(
            trace_id="t1",
            rating="down",
            comment=f"I paid with {CARD}, mail me at jane.doe@example.com",
            corrected_answer=f"Refund goes to {CARD}; contact ops@example.org",
        ),
    )
    (stored,) = await feedback.list_for_tenant("tenant-a")
    for text in (stored.comment, stored.corrected_answer):
        assert text is not None
        assert "4111" not in text and "@example" not in text
    assert stored.comment.startswith("I paid with ")
    assert stored.corrected_answer.startswith("Refund goes to ")


async def test_text_without_pii_is_stored_verbatim_and_none_stays_none() -> None:
    service, feedback = await rig()
    await service.submit(
        IDENTITY,
        FeedbackRequest(
            trace_id="t1",
            rating="down",
            comment="order 12345 is late",
            corrected_answer="ten years",
        ),
    )
    await service.submit(IDENTITY, FeedbackRequest(trace_id="t1", rating="up"))
    first, second = await feedback.list_for_tenant("tenant-a")
    assert (first.comment, first.corrected_answer) == ("order 12345 is late", "ten years")
    assert (second.comment, second.corrected_answer, second.candidate_state) == (None, None, None)


async def test_a_correction_that_is_only_pii_is_still_a_pending_candidate_with_a_token() -> None:
    service, feedback = await rig()
    response = await service.submit(
        IDENTITY, FeedbackRequest(trace_id="t1", rating="down", corrected_answer=CARD)
    )
    assert response.candidate_state is not None
    (stored,) = await feedback.list_for_tenant("tenant-a")
    assert stored.corrected_answer and "4111" not in stored.corrected_answer
