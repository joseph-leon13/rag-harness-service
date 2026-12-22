"""A thread's sources must survive a lost trace.

The answer is checkpointed by the synthesize node; its trace is saved afterwards. When that save
fails (or the process dies in between), the documents behind the answer are still in the thread's
history, so they must still gate every continuation and the review queue."""

from dataclasses import replace
from typing import Any

import pytest

from rag_harness_service.core.exceptions import FeedbackNotFoundError, ThreadStaleError
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.harness.context import SYNTHESIZE_NODE
from rag_harness_service.repositories.memory import (
    InMemoryEvalDatasetRepository,
    InMemoryFeedbackRepository,
)
from rag_harness_service.schemas.feedback import FeedbackRequest
from rag_harness_service.schemas.rag import QueryRequest, ResumeRequest, RewindRequest
from rag_harness_service.services.feedback import CandidateReviewService, FeedbackService
from rag_harness_service.services.provenance import SourceAuthority
from tests.authzhelpers import default_engine
from tests.harness import conftest as harness_fixtures
from tests.harness.conftest import Stack, make_identity

X_DOC, X_TEXT = "x-doc", "alpha beta gamma delta"
Y_DOC, Y_TEXT = "y-doc", "zeta eta theta iota"
LOW_Y_QUESTION = "zeta kappa lambda mu"  # cosine 0.25 against Y_TEXT: stops at approval
MARKER = "answer-built-on-x"
THREAD = "lost"
CALLER = make_identity()
stack_factory = harness_fixtures.stack_factory  # the in-memory harness fixture


def _responder(messages: list[Any]) -> str:
    return MARKER if X_TEXT in str(messages[-1].content) else "an answer about y"


async def _world(build, **settings: Any) -> Stack:
    stack = build(retrieval_top_k=1, synth_responder=_responder, **settings)
    await stack.seed(X_DOC, X_TEXT)
    await stack.seed(Y_DOC, Y_TEXT)
    return stack


async def _ask(stack: Stack, question: str) -> Any:
    return await stack.service.query(CALLER, QueryRequest(question=question, thread_id=THREAD))


async def _turn_whose_trace_is_lost(stack: Stack, monkeypatch) -> None:
    async def failing(record):
        raise RuntimeError("trace store unavailable")

    with monkeypatch.context() as patcher:
        patcher.setattr(stack.traces, "save", failing)
        with pytest.raises(RuntimeError, match="trace store unavailable"):
            await _ask(stack, X_TEXT)


async def _raise_above_caller(stack: Stack) -> None:
    await stack.seed(X_DOC, X_TEXT, classification=Classification.CONFIDENTIAL)


async def _state(stack: Stack) -> dict[str, Any]:
    return (await stack.graph.aget_state(stack.config(CALLER, THREAD))).values


async def _continue(stack: Stack, verb: str) -> Any:
    """Turn two (only y-doc), then returns the third call as a coroutine factory."""
    second = await _ask(stack, LOW_Y_QUESTION if verb == "resume" else Y_TEXT)
    assert second.retrieved_doc_ids == [Y_DOC]
    service = stack.service
    if verb == "resume":
        return lambda: service.resume(CALLER, THREAD, ResumeRequest(approved=True))
    follow_up = QueryRequest(question=Y_TEXT, thread_id=THREAD)
    if verb == "query":
        return lambda: service.query(CALLER, follow_up)
    if verb == "stream":

        async def stream() -> list[Any]:
            events = await service.open_stream(CALLER, follow_up)
            return [event async for event in events]

        return stream
    listing = await service.list_checkpoints(CALLER, THREAD)
    checkpoint = next(c for c in listing.checkpoints if c.next_nodes == [SYNTHESIZE_NODE])
    request = RewindRequest(
        checkpoint_id=checkpoint.checkpoint_id, question=Y_TEXT if verb == "fork" else None
    )
    return lambda: service.rewind(CALLER, THREAD, request)


VERBS = ["query", "stream", "resume", "replay", "fork"]


@pytest.mark.parametrize("verb", VERBS)
async def test_a_source_of_a_turn_with_a_lost_trace_still_gates_the_thread(
    stack_factory,
    monkeypatch,
    verb,
):
    stack = await _world(stack_factory, hitl=verb == "resume")
    await _turn_whose_trace_is_lost(stack, monkeypatch)
    third = await _continue(stack, verb)
    await _raise_above_caller(stack)
    calls_before = len(stack.synth.calls)

    with pytest.raises(ThreadStaleError):
        await third()

    assert len(stack.synth.calls) == calls_before


@pytest.mark.parametrize("verb", VERBS)
async def test_the_same_sequence_continues_while_the_source_stays_readable(
    stack_factory,
    monkeypatch,
    verb,
):
    """Positive control: the third call reaches the model with turn one's answer in its history."""
    stack = await _world(stack_factory, hitl=verb == "resume")
    await _turn_whose_trace_is_lost(stack, monkeypatch)
    third = await _continue(stack, verb)

    await third()

    assert any(MARKER in str(message.content) for message in stack.synth.calls[-1])


@pytest.mark.parametrize("change", ["unchanged", "reclassified"])
async def test_a_review_candidate_inherits_the_sources_of_a_turn_with_a_lost_trace(
    stack_factory,
    monkeypatch,
    change,
):
    stack = await _world(stack_factory)
    await _turn_whose_trace_is_lost(stack, monkeypatch)
    second = await _ask(stack, Y_TEXT)
    examples = InMemoryEvalDatasetRepository()
    feedback = InMemoryFeedbackRepository(examples)
    submitted = await FeedbackService(stack.traces, feedback).submit(
        CALLER,
        FeedbackRequest(trace_id=second.trace_id, rating="down", corrected_answer="better"),
    )
    engine = default_engine()
    review = CandidateReviewService(
        policy=engine,
        authority=SourceAuthority(stack.vectors, engine),
        traces=stack.traces,
        feedback=feedback,
    )
    reviewer = replace(make_identity(user_id="reviewer"), roles=frozenset({"admin"}))
    if change == "reclassified":
        await _raise_above_caller(stack)

    listed = [c.feedback_id for c in await review.list_pending(reviewer)]

    if change == "unchanged":
        assert listed == [submitted.feedback_id]
        await review.review(reviewer, submitted.feedback_id, approve=True)
        return
    assert listed == []
    for approve in (True, False):
        with pytest.raises(FeedbackNotFoundError):
            await review.review(reviewer, submitted.feedback_id, approve=approve)
    assert await examples.list_for_tenant(CALLER.tenant_id) == []


async def test_sources_outlive_the_messages_that_compaction_removes(
    stack_factory,
    monkeypatch,
):
    stack = await _world(stack_factory, compaction_trigger_pairs=2, compaction_keep_pairs=1)
    await _turn_whose_trace_is_lost(stack, monkeypatch)
    await _ask(stack, Y_TEXT)
    await _ask(stack, Y_TEXT)  # two pairs in the history: compaction runs before this turn
    values = await _state(stack)
    assert stack.fast.calls and values["summary"]
    assert not any(X_TEXT in str(message.content) for message in values["messages"])
    assert X_DOC in values["source_doc_ids"]
    await _raise_above_caller(stack)

    with pytest.raises(ThreadStaleError):
        await _ask(stack, Y_TEXT)


@pytest.mark.parametrize("approved", [True, False], ids=["approve", "decline"])
async def test_only_a_turn_whose_text_enters_the_history_adds_sources(
    stack_factory,
    approved,
):
    stack = await _world(stack_factory, hitl=True)
    await _ask(stack, X_TEXT)
    await _ask(stack, LOW_Y_QUESTION)

    await stack.service.resume(CALLER, THREAD, ResumeRequest(approved=approved))

    assert (await _state(stack))["source_doc_ids"] == ([X_DOC, Y_DOC] if approved else [X_DOC])


async def test_a_thread_checkpointed_without_the_field_is_still_gated(
    stack_factory,
):
    stack = await _world(stack_factory)
    chunk = {"doc_id": X_DOC}
    await stack.graph.aupdate_state(
        stack.config(CALLER, THREAD), {"retrieved": [chunk]}, as_node=SYNTHESIZE_NODE
    )
    assert not (await _state(stack)).get("source_doc_ids")
    await _raise_above_caller(stack)

    with pytest.raises(ThreadStaleError):
        await _ask(stack, Y_TEXT)


async def test_a_trace_saved_without_the_field_still_gates_the_thread(
    stack_factory,
):
    from tests.contract.test_contract_records import make_trace

    stack = await _world(stack_factory)
    await stack.traces.save(
        make_trace("old", user_id=CALLER.user_id, thread_id=THREAD, retrieved_doc_ids=(X_DOC,))
    )
    await _raise_above_caller(stack)

    with pytest.raises(ThreadStaleError):
        await _ask(stack, Y_TEXT)
