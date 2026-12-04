"""Item 4: HITL low-confidence review. retrieve and approval are separate nodes, so the search
never runs twice on resume; approved=False stops; edited_question re-retrieves once."""

import pytest
from langgraph.types import Command

from rag_harness_service.core.exceptions import (
    ThreadAwaitingApprovalError,
    ThreadNotAwaitingApprovalError,
    ThreadNotFoundError,
)
from rag_harness_service.core.flags import FlagName
from rag_harness_service.harness.context import APPROVAL_NODE, thread_config
from rag_harness_service.harness.state import new_turn_input
from rag_harness_service.models.domain import TurnStatus
from rag_harness_service.schemas.rag import QueryRequest, ResumeRequest
from tests.harness.conftest import (
    DOC_TEXT,
    HIGH_CONFIDENCE_QUESTION,
    LOW_CONFIDENCE_QUESTION,
    make_context,
    make_identity,
)


def turn_input(question: str):
    return new_turn_input(turn_id="trace-1", question=question, model_alias="smart")


async def start_review(stack, thread="t1", question=LOW_CONFIDENCE_QUESTION):
    await stack.seed("doc-a", DOC_TEXT)
    identity = make_identity()
    config = thread_config(identity, thread)
    context = make_context(identity, stack.settings)
    out = await stack.graph.ainvoke(turn_input(question), config, context=context)
    return identity, config, context, out


async def test_low_confidence_interrupts_with_payload_and_pauses_before_synthesis(stack_factory):
    stack = stack_factory(hitl=True)
    _, config, _, out = await start_review(stack)
    interrupts = out["__interrupt__"]
    assert len(interrupts) == 1
    payload = interrupts[0].value
    assert payload["kind"] == "low_confidence_review"
    assert payload["question"] == LOW_CONFIDENCE_QUESTION
    assert payload["confidence"] == pytest.approx(0.25, abs=0.01)
    assert payload["threshold"] == stack.settings.hitl_min_confidence == 0.35
    assert [c["doc_id"] for c in payload["candidates"]] == ["doc-a"]
    assert payload["candidates"][0]["snippet"] == DOC_TEXT
    assert stack.synth.calls == []
    assert (await stack.graph.aget_state(config)).next == (APPROVAL_NODE,)


async def test_approve_answers_and_does_not_search_again(stack_factory):
    stack = stack_factory(hitl=True)
    identity, config, context, _ = await start_review(stack)
    out = await stack.graph.ainvoke(
        Command(resume={"approved": True, "edited_question": None}), config, context=context
    )
    assert "__interrupt__" not in out
    assert out["status"] == TurnStatus.ANSWERED.value
    assert out["hitl_reviewed"] is True
    assert out["retrieval_attempts"] == 1
    assert out["execution_modes"] == ["retrieval", "hitl_review", "synthesis"]
    assert stack.embeddings.query_calls == 1  # query + resume = ONE search
    assert len(stack.synth.calls) == 1


async def test_decline_stops_without_answer_messages_or_model_call(stack_factory):
    stack = stack_factory(hitl=True)
    _, config, context, _ = await start_review(stack)
    out = await stack.graph.ainvoke(
        Command(resume={"approved": False, "edited_question": "ignored"}), config, context=context
    )
    assert out["status"] == TurnStatus.DECLINED.value
    assert out["answer"] is None
    assert not out.get("messages")
    assert out["execution_modes"] == ["retrieval", "hitl_review", "hitl_declined"]
    assert out["effective_question"] == LOW_CONFIDENCE_QUESTION  # an edit on a decline is ignored
    assert stack.synth.calls == []
    assert (await stack.graph.aget_state(config)).next == ()  # the graph ended


@pytest.mark.parametrize(
    "decision",
    [
        "yes",  # not a mapping
        {"approved": "true"},  # truthy but not the boolean True
        {"approved": 1},
        {"approved": None},
    ],
)
async def test_anything_but_explicit_true_is_a_decline(stack_factory, decision):
    stack = stack_factory(hitl=True)
    _, config, context, _ = await start_review(stack)
    out = await stack.graph.ainvoke(Command(resume=decision), config, context=context)
    assert out["status"] == TurnStatus.DECLINED.value
    assert out["answer"] is None
    assert stack.synth.calls == []


async def test_edited_question_reretrieves_once_with_edited_text_and_never_interrupts_again(
    stack_factory,
):
    stack = stack_factory(hitl=True)
    _, config, context, _ = await start_review(stack)
    # Still low confidence against the document: a second interrupt would be the bug.
    edited = "alpha omega sigma tau"
    out = await stack.graph.ainvoke(
        Command(resume={"approved": True, "edited_question": edited}), config, context=context
    )
    assert "__interrupt__" not in out
    assert out["status"] == TurnStatus.ANSWERED.value
    assert out["effective_question"] == edited
    assert out["question"] == LOW_CONFIDENCE_QUESTION
    assert out["retrieval_attempts"] == 2
    assert stack.embeddings.query_calls == 2
    assert out["execution_modes"] == [
        "retrieval",
        "hitl_review",
        "hitl_edited_question",
        "synthesis",
    ]
    # history records what was actually answered
    assert out["messages"][0].content == edited
    assert edited in stack.synth.calls[0][-1].content


async def test_edited_question_that_matches_retrieves_with_the_edited_vector(stack_factory):
    stack = stack_factory(hitl=True)
    _, config, context, _ = await start_review(stack)
    out = await stack.graph.ainvoke(
        Command(resume={"approved": True, "edited_question": HIGH_CONFIDENCE_QUESTION}),
        config,
        context=context,
    )
    assert out["confidence"] == pytest.approx(1.0)  # retrieval ran on the edited text
    assert stack.embeddings.query_calls == 2


async def test_blank_or_unchanged_edit_does_not_trigger_a_second_retrieval(stack_factory):
    for edited in ("   ", LOW_CONFIDENCE_QUESTION, None):
        stack = stack_factory(hitl=True)
        _, config, context, _ = await start_review(stack)
        out = await stack.graph.ainvoke(
            Command(resume={"approved": True, "edited_question": edited}),
            config,
            context=context,
        )
        assert out["retrieval_attempts"] == 1
        assert stack.embeddings.query_calls == 1
        assert out["effective_question"] == LOW_CONFIDENCE_QUESTION


async def test_high_confidence_never_interrupts(stack_factory):
    stack = stack_factory(hitl=True)
    await stack.seed("doc-a", DOC_TEXT)
    identity = make_identity()
    out = await stack.graph.ainvoke(
        turn_input(HIGH_CONFIDENCE_QUESTION),
        thread_config(identity, "t1"),
        context=make_context(identity, stack.settings),
    )
    assert "__interrupt__" not in out and out["needs_review"] is False


# ---- the three ways HITL is switched off ---------------------------------------------------


async def query_low_confidence(stack, **kwargs):
    await stack.seed("doc-a", DOC_TEXT)
    return await stack.service.query(
        make_identity(), QueryRequest(question=LOW_CONFIDENCE_QUESTION, thread_id="t1"), **kwargs
    )


async def test_service_interrupts_by_default(stack_factory):
    stack = stack_factory(hitl=True)
    response = await query_low_confidence(stack)
    assert response.status is TurnStatus.AWAITING_APPROVAL
    assert response.interrupt["kind"] == "low_confidence_review"
    assert response.answer is None and response.trace_id is None
    assert await stack.traces.list_for_thread("tenant-a", "t1") == []


async def test_killswitch_false_means_no_interrupt(stack_factory):
    stack = stack_factory(enable_hitl_low_confidence=False)
    response = await query_low_confidence(stack)
    assert response.status is TurnStatus.ANSWERED and response.interrupt is None


async def test_flag_off_means_no_interrupt(stack_factory):
    stack = stack_factory(hitl=True)
    await stack.disable_flag(FlagName.HITL_LOW_CONFIDENCE)
    response = await query_low_confidence(stack)
    assert response.status is TurnStatus.ANSWERED and response.interrupt is None


async def test_force_hitl_disabled_means_no_interrupt(stack_factory):
    stack = stack_factory(hitl=True)
    response = await query_low_confidence(stack, force_hitl_disabled=True)
    assert response.status is TurnStatus.ANSWERED and response.interrupt is None


async def test_flag_on_and_killswitch_on_but_forced_off_still_answers_low_confidence(
    stack_factory,
):
    stack = stack_factory(hitl=True)
    response = await query_low_confidence(stack, origin="eval", force_hitl_disabled=True)
    assert response.status is TurnStatus.ANSWERED
    assert "eval" in response.execution_modes


# ---- service-level resume ------------------------------------------------------------------


async def test_service_resume_approve_answers_and_saves_one_trace(stack_factory):
    stack = stack_factory(hitl=True)
    await query_low_confidence(stack)
    response = await stack.service.resume(make_identity(), "t1", ResumeRequest(approved=True))
    assert response.status is TurnStatus.ANSWERED
    assert response.trace_id
    assert response.thread_id == "t1"
    assert stack.embeddings.query_calls == 1
    assert len(await stack.traces.list_for_thread("tenant-a", "t1")) == 1


async def test_service_resume_decline_saves_no_trace_and_no_episode(stack_factory):
    stack = stack_factory(hitl=True)
    await query_low_confidence(stack)
    response = await stack.service.resume(make_identity(), "t1", ResumeRequest(approved=False))
    assert response.status is TurnStatus.DECLINED
    assert response.answer is None and response.trace_id is None
    assert response.citations_verified is None
    assert await stack.traces.list_for_thread("tenant-a", "t1") == []
    assert await stack.episodic.recent("tenant-a", "user-1") == []
    assert stack.synth.calls == []


async def test_service_resume_redacts_the_edited_question(stack_factory):
    stack = stack_factory(hitl=True)
    await query_low_confidence(stack)
    response = await stack.service.resume(
        make_identity(),
        "t1",
        ResumeRequest(approved=True, edited_question="alpha card 4111 1111 1111 1111"),
    )
    assert response.status is TurnStatus.ANSWERED
    prompt_text = " ".join(str(m.content) for m in stack.synth.calls[0])
    assert "4111" not in prompt_text and "<redacted:card>" in prompt_text
    record = (await stack.traces.list_for_thread("tenant-a", "t1"))[0]
    assert "4111" not in record.effective_question


async def test_new_query_on_awaiting_thread_conflicts_and_keeps_the_pending_review(stack_factory):
    stack = stack_factory(hitl=True)
    await query_low_confidence(stack)
    with pytest.raises(ThreadAwaitingApprovalError):
        await stack.service.query(
            make_identity(), QueryRequest(question="something else", thread_id="t1")
        )
    # the original review is still resumable
    response = await stack.service.resume(make_identity(), "t1", ResumeRequest(approved=True))
    assert response.status is TurnStatus.ANSWERED


async def test_resume_on_a_thread_that_is_not_awaiting_is_a_conflict(stack_factory):
    stack = stack_factory(hitl=True)
    await stack.seed("doc-a", DOC_TEXT)
    identity = make_identity()
    await stack.service.query(
        identity, QueryRequest(question=HIGH_CONFIDENCE_QUESTION, thread_id="t1")
    )
    with pytest.raises(ThreadNotAwaitingApprovalError) as raised:
        await stack.service.resume(identity, "t1", ResumeRequest(approved=True))
    assert raised.value.http_status == 409


async def test_resume_twice_second_is_a_conflict(stack_factory):
    stack = stack_factory(hitl=True)
    await query_low_confidence(stack)
    await stack.service.resume(make_identity(), "t1", ResumeRequest(approved=True))
    with pytest.raises(ThreadNotAwaitingApprovalError):
        await stack.service.resume(make_identity(), "t1", ResumeRequest(approved=True))


async def test_resume_unknown_thread_is_404_and_foreign_tenant_is_404(stack_factory):
    stack = stack_factory(hitl=True)
    await query_low_confidence(stack)
    with pytest.raises(ThreadNotFoundError):
        await stack.service.resume(make_identity(), "never-used", ResumeRequest(approved=True))
    with pytest.raises(ThreadNotFoundError):
        await stack.service.resume(
            make_identity(tenant_id="tenant-b"), "t1", ResumeRequest(approved=True)
        )
    # tenant-a's review is untouched by the foreign attempt
    response = await stack.service.resume(make_identity(), "t1", ResumeRequest(approved=True))
    assert response.status is TurnStatus.ANSWERED
