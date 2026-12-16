"""The pipeline through the harness and the service: diagnostics in the response, the trace and
the checkpoint; modes; the one flag read; the strict-msgpack round trip."""

import json
import logging
from collections.abc import Iterator

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde import jsonplus
from langgraph.checkpoint.serde.event_hooks import SerdeEvent, register_serde_event_listener

from rag_harness_service.core.flags import FlagName
from rag_harness_service.models.domain import TurnStatus
from rag_harness_service.repositories.checkpoint import build_strict_serde
from rag_harness_service.retrieval.config import RetrievalConfig
from rag_harness_service.retrieval.contracts import STAGE_ORDER
from rag_harness_service.schemas.rag import QueryRequest, ResumeRequest
from tests.harness.conftest import (
    DOC_TEXT,
    HIGH_CONFIDENCE_QUESTION,
    LOW_CONFIDENCE_QUESTION,
    make_identity,
)
from tests.retrievalhelpers import build_env, tech_profile

BLOCKED = "Blocked deserialization"
ANSWER = "The answer cites [doc-a]."


def ask(question: str = HIGH_CONFIDENCE_QUESTION, thread_id: str = "t1") -> QueryRequest:
    return QueryRequest(question=question, thread_id=thread_id)


@pytest.fixture(autouse=True)
def serde_events(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[SerdeEvent]]:
    """langgraph logs each blocked type once per process: reset that and count the public events."""
    for name in ("_warned_blocked_types", "_warned_unregistered_types"):
        monkeypatch.setattr(jsonplus, name, set())
    events: list[SerdeEvent] = []
    unregister = register_serde_event_listener(events.append)
    yield events
    unregister()


# ---- the response, the trace ----------------------------------------------------------------


async def test_an_answered_response_carries_the_diagnostics_and_no_text(stack_factory):
    stack = stack_factory(synth_responder=lambda _m: ANSWER)
    await stack.seed("doc-a", DOC_TEXT)

    response = await stack.service.query(make_identity(), ask())

    assert response.status is TurnStatus.ANSWERED and response.retrieval is not None
    assert tuple(stage.stage for stage in response.retrieval.stages) == STAGE_ORDER
    public = response.retrieval.model_dump_json()
    for text in (DOC_TEXT, HIGH_CONFIDENCE_QUESTION, "doc-a", "alpha"):
        assert text not in public
    assert set(json.loads(public)) == {
        "config_hash",
        "total_ms",
        "stages",
        "stale_embedding_chunks",
        "stale_analyzer_chunks",
        "degraded_legs",
        "permission_violations",
    }


async def test_the_trace_stores_the_config_hash_and_the_same_diagnostics(stack_factory):
    stack = stack_factory(synth_responder=lambda _m: ANSWER)
    await stack.seed("doc-a", DOC_TEXT)

    response = await stack.service.query(make_identity(), ask())
    trace = await stack.traces.get("tenant-a", response.trace_id)

    assert trace.retrieval_config_hash == response.retrieval.config_hash
    assert trace.retrieval_diagnostics["config_hash"] == response.retrieval.config_hash
    assert [s["stage"] for s in trace.retrieval_diagnostics["stages"]] == list(STAGE_ORDER)
    assert DOC_TEXT not in json.dumps(trace.retrieval_diagnostics)


async def test_the_config_hash_follows_the_configuration_not_the_question(stack_factory):
    stack = stack_factory(synth_responder=lambda _m: ANSWER)
    await stack.seed("doc-a", DOC_TEXT)
    identity = make_identity()

    first = await stack.service.query(identity, ask(thread_id="t1"))
    second = await stack.service.query(identity, ask("something else entirely", "t2"))
    await stack.disable_flag(FlagName.RETRIEVAL_DIVERSITY)  # no effect: no knob is set
    third = await stack.service.query(identity, ask(thread_id="t3"))

    assert first.retrieval.config_hash == second.retrieval.config_hash
    assert third.retrieval.config_hash == first.retrieval.config_hash

    hybrid = stack_factory(
        synth_responder=lambda _m: ANSWER,
        profile=tech_profile(),
        retrieval_lexical_enabled=True,
    )
    await hybrid.seed("doc-a", DOC_TEXT)
    other = await hybrid.service.query(identity, ask())
    assert other.retrieval.config_hash != first.retrieval.config_hash


async def test_an_awaiting_response_and_the_resumed_one_both_carry_the_diagnostics(stack_factory):
    stack = stack_factory(hitl=True, synth_responder=lambda _m: ANSWER)
    await stack.seed("doc-a", DOC_TEXT)
    identity = make_identity()

    paused = await stack.service.query(identity, ask(LOW_CONFIDENCE_QUESTION))
    assert paused.status is TurnStatus.AWAITING_APPROVAL
    assert paused.retrieval is not None
    assert LOW_CONFIDENCE_QUESTION not in paused.retrieval.model_dump_json()

    declined = await stack.service.resume(identity, "t1", ResumeRequest(approved=False))
    assert declined.status is TurnStatus.DECLINED
    assert declined.retrieval is not None

    paused_again = await stack.service.query(identity, ask(LOW_CONFIDENCE_QUESTION, thread_id="t2"))
    answered = await stack.service.resume(identity, "t2", ResumeRequest(approved=True))
    assert answered.status is TurnStatus.ANSWERED
    assert answered.retrieval.config_hash == paused_again.retrieval.config_hash


async def test_a_state_without_diagnostics_still_completes_a_turn(stack_factory):
    # a checkpoint written before the key existed: it is read with .get
    stack = stack_factory(synth_responder=lambda _m: ANSWER)
    await stack.seed("doc-a", DOC_TEXT)
    response = await stack.service.query(make_identity(), ask())
    values = {
        key: value
        for key, value in (await stack.graph.aget_state(_config(stack))).values.items()
        if key != "retrieval_diagnostics"
    }

    again = await stack.service._complete_turn(make_identity(), "t1", values, None, "api")

    assert again.status is TurnStatus.ANSWERED and again.retrieval is None
    assert response.retrieval is not None


def _config(stack):
    return stack.config(make_identity(), "t1")


# ---- strict msgpack ----------------------------------------------------------------------------


async def test_state_holding_diagnostics_round_trips_the_strict_checkpoint_serde(
    stack_factory, caplog, serde_events
):
    caplog.set_level(logging.DEBUG)
    saver = InMemorySaver(serde=build_strict_serde())
    stack = stack_factory(saver=saver, hitl=True, synth_responder=lambda _m: ANSWER)
    await stack.seed("doc-a", DOC_TEXT)
    identity = make_identity()

    await stack.service.query(identity, ask(LOW_CONFIDENCE_QUESTION))  # checkpointed mid-turn
    snapshot = await stack.graph.aget_state(_config(stack))
    resumed = await stack.service.resume(identity, "t1", ResumeRequest(approved=True))

    diagnostics = snapshot.values["retrieval_diagnostics"]
    assert isinstance(diagnostics, dict) and diagnostics["stages"][0]["stage"] == "query"
    assert resumed.retrieval is not None
    assert [r.getMessage() for r in caplog.records if BLOCKED in r.getMessage()] == []
    assert [e for e in serde_events if e["kind"] == "msgpack_blocked"] == []


# ---- modes, flags, the one read -----------------------------------------------------------------


async def test_a_stack_without_a_profile_is_dense_only_and_adds_no_hybrid_modes(stack_factory):
    stack = stack_factory(synth_responder=lambda _m: ANSWER)
    await stack.seed("doc-a", DOC_TEXT)

    response = await stack.service.query(make_identity(), ask())

    assert not {"retrieval_hybrid", "retrieval_stale_analyzer", "retrieval_degraded"} & set(
        response.execution_modes
    )


async def test_hybrid_retrieval_marks_the_mode_and_stale_analyzer_chunks(stack_factory):
    stack = stack_factory(
        synth_responder=lambda _m: ANSWER, profile=tech_profile(), retrieval_lexical_enabled=True
    )
    await stack.seed("doc-a", DOC_TEXT)  # seeded without an analyzer stamp: lexical cannot see it

    response = await stack.service.query(make_identity(), ask())

    modes = set(response.execution_modes)
    assert {"retrieval", "retrieval_hybrid", "retrieval_stale_analyzer"} <= modes
    assert response.retrieval.stale_analyzer_chunks == 1
    assert response.retrieved_doc_ids == ["doc-a"]


async def test_a_failing_lexical_leg_degrades_the_turn_instead_of_failing_it(stack_factory):
    stack = stack_factory(
        synth_responder=lambda _m: ANSWER, profile=tech_profile(), retrieval_lexical_enabled=True
    )
    await stack.seed("doc-a", DOC_TEXT)

    async def boom(*args, **kwargs):
        raise RuntimeError("index unreachable")

    stack.vectors.search_lexical = boom

    response = await stack.service.query(make_identity(), ask())

    assert response.status is TurnStatus.ANSWERED
    assert "retrieval_degraded" in response.execution_modes
    assert "retrieval_hybrid" not in response.execution_modes
    assert response.retrieval.degraded_legs == ["lexical"]
    assert "index unreachable" not in response.retrieval.model_dump_json()


async def test_default_settings_serve_hybrid_and_a_failing_lexical_leg_degrades_not_fails(
    stack_factory,
):
    # no retrieval_* override: the service default is hybrid, and the turn path is non-strict
    stack = stack_factory(synth_responder=lambda _m: ANSWER, profile=tech_profile())
    assert stack.settings.retrieval_lexical_enabled is True
    await stack.seed("doc-a", DOC_TEXT)

    async def boom(*args, **kwargs):
        raise RuntimeError("index unreachable")

    stack.vectors.search_lexical = boom

    response = await stack.service.query(make_identity(), ask())

    assert response.status is TurnStatus.ANSWERED
    assert response.retrieval.degraded_legs == ["lexical"]
    assert response.retrieved_doc_ids == ["doc-a"]


async def test_the_lexical_killswitch_turns_the_leg_off_for_the_next_turn(stack_factory):
    stack = stack_factory(
        synth_responder=lambda _m: ANSWER, profile=tech_profile(), retrieval_lexical_enabled=True
    )
    await stack.seed("doc-a", DOC_TEXT)
    on = await stack.service.query(make_identity(), ask(thread_id="t1"))
    await stack.disable_flag(FlagName.RETRIEVAL_LEXICAL)

    off = await stack.service.query(make_identity(), ask(thread_id="t2"))

    skipped = {s.stage: s.skipped for s in off.retrieval.stages}
    assert skipped["lexical"] is True
    assert {s.stage: s.skipped for s in on.retrieval.stages}["lexical"] is False
    assert "retrieval_hybrid" not in off.execution_modes
    assert "retrieval_hybrid" in on.execution_modes


async def test_the_context_reads_the_flag_store_once_for_the_retrieval_flags(stack_factory):
    stack = stack_factory()
    reads: list[int] = []
    original = stack.flag_store.all

    async def counting():
        reads.append(1)
        return await original()

    stack.flag_store.all = counting

    context = await stack.service._context(make_identity(), False)

    assert reads == [1]
    assert context.retrieval.legs == ("dense",)


async def test_retrieve_only_uses_the_resolved_configuration(stack_factory):
    stack = stack_factory()
    await stack.seed("doc-a", DOC_TEXT)

    chunks = await stack.service.retrieve_only(make_identity(), DOC_TEXT)

    assert [c["doc_id"] for c in chunks] == ["doc-a"]
    assert chunks[0]["legs"] == ["dense"]


async def test_a_hybrid_shaped_state_round_trips_the_strict_serde(caplog, serde_events):
    # chunks carrying legs, fused_score and parent_id, plus the diagnostics of their run
    caplog.set_level(logging.DEBUG)
    env = build_env()
    await env.ingest(
        "parts",
        b"entity_id,notes,bin_location\n"
        b'E1333,"hex compressor, large",A-80-27\nE1334,"flat washer",B-11-02\n',
        filename="parts.csv",
    )
    await env.ingest("note", "hex compressor installation note E1333")
    outcome = await env.run(
        "E1333 compressor washer", RetrievalConfig(lexical=True, identifier=True)
    )
    assert any("parent_id" in c for c in outcome.chunks)
    assert all("fused_score" in c and c["legs"] for c in outcome.chunks)
    state = {
        "retrieved": outcome.chunks,
        "retrieval_diagnostics": outcome.diagnostics.to_public(),
        "confidence": outcome.confidence,
    }
    serde = build_strict_serde()

    restored = serde.loads_typed(serde.dumps_typed(state))

    assert restored == state
    assert [r.getMessage() for r in caplog.records if BLOCKED in r.getMessage()] == []
    assert [e for e in serde_events if e["kind"] == "msgpack_blocked"] == []
