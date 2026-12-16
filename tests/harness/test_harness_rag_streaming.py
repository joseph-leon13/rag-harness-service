"""Item 8: streaming. Token events come ONLY from the synthesize node, the join equals the final
answer exactly (catches both duplication traps); interrupts and errors are terminal events."""

import asyncio

import pytest
from langchain_core.messages import AIMessageChunk

from rag_harness_service.core.exceptions import (
    InvalidRequestError,
    ThreadAwaitingApprovalError,
    UnknownModelAliasError,
    UnknownSkillError,
)
from rag_harness_service.harness.prompting import message_text
from rag_harness_service.harness.state import INSUFFICIENT_CONTEXT_ANSWER
from rag_harness_service.models.domain import TurnStatus
from rag_harness_service.schemas.rag import QueryRequest
from rag_harness_service.services.contracts import (
    ErrorEvent,
    FinalEvent,
    InterruptEvent,
    TokenEvent,
)
from tests.harness.conftest import (
    DOC_TEXT,
    HIGH_CONFIDENCE_QUESTION,
    LOW_CONFIDENCE_QUESTION,
    make_identity,
)

ANSWER = "Per the documents [doc-a] the answer is alpha beta."


def ask(question: str = HIGH_CONFIDENCE_QUESTION, thread_id: str = "t1", **kwargs):
    return QueryRequest(question=question, thread_id=thread_id, **kwargs)


async def collect(stack, request, identity=None):
    stream = await stack.service.open_stream(identity or make_identity(), request)
    return [event async for event in stream]


def bad_thread_request() -> QueryRequest:
    # the schema already rejects ':'; construct unvalidated to prove the service checks too
    return QueryRequest.model_construct(
        question="q", thread_id="bad:id", model_alias=None, skill=None
    )


def tokens_of(events) -> list[str]:
    return [event.text for event in events if isinstance(event, TokenEvent)]


async def test_tokens_then_exactly_one_final_and_join_equals_the_answer(stack_factory):
    stack = stack_factory(synth_responder=lambda _m: ANSWER)
    await stack.seed("doc-a", DOC_TEXT)
    events = await collect(stack, ask())
    assert isinstance(events[-1], FinalEvent)
    assert [type(e) for e in events[:-1]] == [TokenEvent] * (len(events) - 1)
    final = events[-1].response
    assert final.status is TurnStatus.ANSWERED and final.answer == ANSWER
    assert "".join(tokens_of(events)) == final.answer  # no duplicate, no double token
    assert len(tokens_of(events)) > 1  # genuinely streamed, not one blob
    assert len(stack.synth.calls) == 1
    assert len(await stack.traces.list_for_thread("tenant-a", "t1")) == 1


async def test_only_synthesize_tokens_appear_when_the_fast_model_also_emits_tokens(stack_factory):
    stack = stack_factory(
        synth_responder=lambda _m: ANSWER,
        fast_responder=lambda _m: "SUMMARY TOKENS MUST NEVER LEAK INTO THE STREAM",
    )
    await stack.seed("doc-a", DOC_TEXT)
    identity = make_identity()
    await stack.seed_pairs(identity, "t1", 9)  # forces a compaction call on the fast model
    events = await collect(stack, ask())
    assert len(stack.fast.calls) == 1  # compaction really ran
    final = events[-1].response
    assert "history_compacted" in final.execution_modes
    joined = "".join(tokens_of(events))
    assert "SUMMARY" not in joined
    assert joined == final.answer == ANSWER


async def test_insufficient_context_answer_streams_once_and_matches_final(stack_factory):
    stack = stack_factory()
    events = await collect(stack, ask("nothing is indexed"))
    assert tokens_of(events) == [INSUFFICIENT_CONTEXT_ANSWER]
    assert events[-1].response.answer == INSUFFICIENT_CONTEXT_ANSWER
    assert stack.synth.calls == []


async def test_second_turn_stream_does_not_replay_first_turn_tokens(stack_factory):
    stack = stack_factory(synth_responder=lambda _m: ANSWER)
    await stack.seed("doc-a", DOC_TEXT)
    await collect(stack, ask())
    events = await collect(stack, ask("second alpha beta"))
    assert "".join(tokens_of(events)) == events[-1].response.answer == ANSWER


async def test_interrupt_event_carries_the_payload_and_there_is_no_final(stack_factory):
    stack = stack_factory(hitl=True)
    await stack.seed("doc-a", DOC_TEXT)
    events = await collect(stack, ask(LOW_CONFIDENCE_QUESTION))
    assert [type(e) for e in events] == [InterruptEvent]
    event = events[0]
    assert event.thread_id == "t1"
    assert event.payload["kind"] == "low_confidence_review"
    assert event.payload["candidates"][0]["doc_id"] == "doc-a"
    assert stack.synth.calls == []
    assert await stack.traces.list_for_thread("tenant-a", "t1") == []
    # the thread is genuinely awaiting: a second stream is refused eagerly
    with pytest.raises(ThreadAwaitingApprovalError):
        await stack.service.open_stream(make_identity(), ask("another"))


async def test_model_failure_is_one_error_event_without_provider_detail(stack_factory):
    stack = stack_factory(synth_fail_with=RuntimeError("secret provider detail"))
    await stack.seed("doc-a", DOC_TEXT)
    events = await collect(stack, ask())
    assert [type(e) for e in events] == [ErrorEvent]
    assert events[0].code == "UPSTREAM_MODEL_ERROR"
    assert "secret provider detail" not in events[0].message
    assert await stack.traces.list_for_thread("tenant-a", "t1") == []


async def test_unexpected_exception_maps_to_internal_error_event(stack_factory):
    stack = stack_factory()
    await stack.seed("doc-a", DOC_TEXT)

    async def explode(*_args, **_kwargs):
        raise ZeroDivisionError("bug")
        yield  # pragma: no cover

    stack.service._astream = explode
    events = await collect(stack, ask())
    assert [type(e) for e in events] == [ErrorEvent]
    assert events[0].code == "INTERNAL_ERROR" and "bug" not in events[0].message


async def test_open_stream_validates_eagerly_before_any_iteration(stack_factory):
    stack = stack_factory()
    identity = make_identity()
    with pytest.raises(UnknownModelAliasError):
        await stack.service.open_stream(identity, ask(model_alias="nope"))
    with pytest.raises(UnknownSkillError):
        await stack.service.open_stream(identity, ask(skill="does-not-exist"))
    with pytest.raises(InvalidRequestError):
        await stack.service.open_stream(identity, bad_thread_request())
    assert stack.embeddings.query_calls == 0


async def test_abandoning_the_stream_releases_the_thread_lock(stack_factory):
    stack = stack_factory(synth_responder=lambda _m: ANSWER)
    await stack.seed("doc-a", DOC_TEXT)
    identity = make_identity()
    stream = await stack.service.open_stream(identity, ask())
    first = await stream.__anext__()
    assert isinstance(first, TokenEvent)
    await stream.aclose()  # client disconnected mid-answer
    response = await asyncio.wait_for(stack.service.query(identity, ask("again alpha")), 5)
    assert response.status is TurnStatus.ANSWERED


async def test_stream_final_matches_the_non_stream_response_shape(stack_factory):
    stack = stack_factory(synth_responder=lambda _m: ANSWER)
    await stack.seed("doc-a", DOC_TEXT)
    identity = make_identity()
    streamed = (await collect(stack, ask(thread_id="s1")))[-1].response
    plain = await stack.service.query(identity, ask(thread_id="p1"))
    skipped = {"trace_id", "thread_id", "retrieval"}
    assert streamed.model_dump(exclude=skipped) == plain.model_dump(exclude=skipped)
    # the diagnostics agree on everything but the wall-clock timings
    assert streamed.retrieval is not None and plain.retrieval is not None
    assert streamed.retrieval.config_hash == plain.retrieval.config_hash
    assert [(s.stage, s.n_in, s.n_out, s.skipped) for s in streamed.retrieval.stages] == [
        (s.stage, s.n_in, s.n_out, s.skipped) for s in plain.retrieval.stages
    ]


# ---- message_text: some providers return chunks with list content ---------------------------


def test_message_text_handles_string_and_block_list_content():
    assert message_text(AIMessageChunk(content="plain")) == "plain"
    blocks = [
        {"type": "text", "text": "hel"},
        {"type": "tool_use", "name": "x", "input": {}},
        {"type": "reasoning_content", "reasoning_content": {"text": "hidden"}},
        {"type": "text", "text": "lo"},
        "!",
    ]
    assert message_text(AIMessageChunk(content=blocks)) == "hello!"
    assert message_text(AIMessageChunk(content=[])) == ""
