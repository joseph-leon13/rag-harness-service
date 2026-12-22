"""Item 9: per-turn fields are reset every turn; only thread fields accumulate. A new state field
must be classified or this file fails (the gate that stops accumulation bugs by construction)."""

import typing

import pytest

from rag_harness_service.core.exceptions import ThreadStaleError
from rag_harness_service.harness.state import (
    PER_TURN_DEFAULTS,
    THREAD_SCOPED_FIELDS,
    HarnessState,
    new_turn_input,
)
from rag_harness_service.schemas.rag import QueryRequest
from tests.harness.conftest import DOC_TEXT, HIGH_CONFIDENCE_QUESTION, make_identity

CARD = "4111 1111 1111 1111"


def test_every_state_field_is_classified_exactly_once():
    fields = set(HarnessState.__annotations__)
    assert fields == THREAD_SCOPED_FIELDS | PER_TURN_DEFAULTS.keys()
    assert THREAD_SCOPED_FIELDS.isdisjoint(PER_TURN_DEFAULTS.keys())


def test_only_the_thread_accumulating_fields_have_a_reducer():
    hints = typing.get_type_hints(HarnessState, include_extras=True)
    unwrapped = {
        name: typing.get_args(hint)[0] if typing.get_origin(hint) is typing.NotRequired else hint
        for name, hint in hints.items()
    }
    reducers = {
        name
        for name, hint in unwrapped.items()
        if typing.get_origin(hint) is typing.Annotated
        and any(callable(meta) for meta in hint.__metadata__)
    }
    assert reducers == {"messages", "source_doc_ids"}


def test_new_turn_input_resets_every_per_turn_field_and_never_touches_thread_fields():
    turn = new_turn_input(
        turn_id="t", question="q", model_alias="smart", execution_modes=["pii_redacted"]
    )
    assert set(turn) == set(PER_TURN_DEFAULTS)
    assert THREAD_SCOPED_FIELDS.isdisjoint(turn)
    assert turn["effective_question"] == "q"
    assert turn["execution_modes"] == ["pii_redacted"]
    assert turn["retrieved"] == [] and turn["answer"] is None


def test_new_turn_input_does_not_share_mutable_defaults_between_turns():
    first = new_turn_input(turn_id="a", question="q", model_alias="smart")
    first["retrieved"].append({"doc_id": "x"})
    first["execution_modes"].append("retrieval")
    first["cited_doc_ids"].append("x")
    second = new_turn_input(turn_id="b", question="q", model_alias="smart")
    assert second["retrieved"] == [] and second["execution_modes"] == []
    assert second["cited_doc_ids"] == []
    assert PER_TURN_DEFAULTS["retrieved"] == [] and PER_TURN_DEFAULTS["execution_modes"] == []


async def test_second_turn_holds_no_first_turn_values_while_messages_accumulate(stack_factory):
    stack = stack_factory(synth_responder=lambda _m: "plain answer without citations")
    await stack.seed("doc-a", DOC_TEXT)
    identity = make_identity()
    config = stack.config(identity, "t1")

    first = await stack.service.query(
        identity, QueryRequest(question=f"{HIGH_CONFIDENCE_QUESTION} {CARD}", thread_id="t1")
    )
    after_first = (await stack.graph.aget_state(config)).values
    assert "pii_redacted" in after_first["execution_modes"]
    assert after_first["retrieved"] and after_first["answer"] == "plain answer without citations"

    stack.synth.responder = lambda _m: "second answer [doc-a]"
    second = await stack.service.query(
        identity, QueryRequest(question="nothing matches zzz qqq", thread_id="t1")
    )
    values = (await stack.graph.aget_state(config)).values

    assert first.trace_id != second.trace_id
    assert values["turn_id"] == second.trace_id
    assert values["execution_modes"] == ["retrieval", "synthesis"]  # no pii_redacted carried over
    assert "pii_redacted" not in second.execution_modes
    assert values["answer"] == "second answer [doc-a]"
    assert values["cited_doc_ids"] == ["doc-a"]
    assert values["question"] == "nothing matches zzz qqq"
    assert values["retrieval_attempts"] == 1
    assert values["hitl_reviewed"] is False
    assert len(values["messages"]) == 4  # two human/AI pairs accumulated
    assert [type(m).__name__ for m in values["messages"]] == ["HumanMessage", "AIMessage"] * 2


async def test_a_second_turn_never_inherits_the_first_turns_retrieval_it_is_refused_instead(
    stack_factory,
):
    stack = stack_factory()
    await stack.seed("doc-a", DOC_TEXT)
    identity = make_identity()
    await stack.service.query(
        identity, QueryRequest(question=HIGH_CONFIDENCE_QUESTION, thread_id="t1")
    )
    # Remove the document: the thread was built from a source that no longer exists, so a
    # second turn is a stale thread (409), not an answer assembled from stored retrieval.
    await stack.vectors.delete_document("tenant-a", "doc-a")
    with pytest.raises(ThreadStaleError):
        await stack.service.query(
            identity, QueryRequest(question=HIGH_CONFIDENCE_QUESTION, thread_id="t1")
        )
