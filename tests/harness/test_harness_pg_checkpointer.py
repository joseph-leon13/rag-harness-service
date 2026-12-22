"""Slice C: the Postgres checkpointer through the real service stack (live test database).

Everything except the models and the checkpointer is the in-memory harness; the saver is the real
AsyncPostgresSaver on its own pool, with the explicit strict serializer."""

import asyncio
import logging
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

import pytest
from langchain_core.documents import Document
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde import jsonplus
from langgraph.checkpoint.serde.event_hooks import SerdeEvent, register_serde_event_listener
from langgraph.types import Command, Interrupt
from psycopg_pool import PoolTimeout

from rag_harness_service.core.config import CheckpointerKind, Settings
from rag_harness_service.core.exceptions import ConfigurationError, ThreadNotFoundError
from rag_harness_service.harness.context import thread_config
from rag_harness_service.models.domain import TurnStatus
from rag_harness_service.repositories.checkpoint import (
    PostgresCheckpointerFactory,
    build_strict_serde,
)
from rag_harness_service.schemas.rag import QueryRequest, ResumeRequest, RewindRequest
from tests.fakes import make_settings
from tests.harness.conftest import (
    DOC_TEXT,
    HIGH_CONFIDENCE_QUESTION,
    LOW_CONFIDENCE_QUESTION,
    Stack,
    StackFactory,
    make_identity,
)
from tests.pgtest import PgUrls

pytestmark = pytest.mark.postgres
BLOCKED = "Blocked deserialization"


def pg_settings(urls: PgUrls, **overrides) -> Settings:
    return make_settings(
        checkpointer=CheckpointerKind.POSTGRES,
        database_url=urls.app,
        db_pool_timeout_seconds=5.0,
        **overrides,
    )


@asynccontextmanager
async def open_saver(urls: PgUrls, **overrides) -> AsyncIterator[BaseCheckpointSaver]:
    async with PostgresCheckpointerFactory(pg_settings(urls, **overrides)).open() as saver:
        yield saver


def ask(question: str = HIGH_CONFIDENCE_QUESTION, thread_id: str = "t1") -> QueryRequest:
    return QueryRequest(question=question, thread_id=thread_id)


@pytest.fixture(autouse=True)
def serde_events(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[SerdeEvent]]:
    """langgraph logs each blocked type ONCE per process (module-level warn-once sets), so a log
    gate alone is order-dependent: an earlier test that blocked a type would hide a regression.
    Reset the sets per test AND count the public, never-deduplicated serde events."""
    for name in ("_warned_blocked_types", "_warned_unregistered_types"):
        monkeypatch.setattr(jsonplus, name, set())
    events: list[SerdeEvent] = []
    unregister = register_serde_event_listener(events.append)
    yield events
    unregister()


def no_blocked_records(caplog: pytest.LogCaptureFixture, events: list[SerdeEvent]) -> None:
    blocked = [r.getMessage() for r in caplog.records if BLOCKED in r.getMessage()]
    assert blocked == []
    assert [e for e in events if e["kind"] == "msgpack_blocked"] == []


# ---- persistence across a simulated process restart ------------------------------------------


async def test_interrupted_thread_resumes_after_the_factory_is_closed_and_reopened(
    pg_clean: PgUrls,
    stack_factory: StackFactory,
    caplog: pytest.LogCaptureFixture,
    serde_events: list[SerdeEvent],
):
    caplog.set_level(logging.DEBUG)
    identity = make_identity()
    async with open_saver(pg_clean) as first_saver:
        first = stack_factory(hitl=True, saver=first_saver)
        await first.seed("doc-a", DOC_TEXT)
        paused = await first.service.query(identity, ask(LOW_CONFIDENCE_QUESTION))
        assert paused.status is TurnStatus.AWAITING_APPROVAL
        assert paused.interrupt is not None and paused.interrupt["kind"] == "low_confidence_review"

    # "restart": a brand-new factory, pool, saver, graph and RagService (no shared process state)
    async with open_saver(pg_clean) as second_saver:
        assert second_saver is not first_saver
        second = stack_factory(hitl=True, saver=second_saver)
        await second.seed("doc-a", DOC_TEXT)  # the new process's own index: the sources must exist
        resumed = await second.service.resume(identity, "t1", ResumeRequest(approved=True))
        assert resumed.status is TurnStatus.ANSWERED
        assert resumed.answer
        assert second.embeddings.query_calls == 0  # the search is part of the checkpointed past
        assert len(second.synth.calls) == 1
        listing = await second.service.list_checkpoints(identity, "t1")
        assert listing.checkpoints[0].status == TurnStatus.ANSWERED.value
    no_blocked_records(caplog, serde_events)


async def test_a_completed_conversation_survives_a_restart_and_keeps_its_history(
    pg_clean: PgUrls, stack_factory: StackFactory
):
    identity = make_identity()
    async with open_saver(pg_clean) as saver:
        stack = stack_factory(saver=saver)
        await stack.seed("doc-a", DOC_TEXT)
        await stack.service.query(identity, ask("first question alpha beta gamma delta"))
    async with open_saver(pg_clean) as saver:
        stack = stack_factory(saver=saver)
        await stack.seed("doc-a", DOC_TEXT)
        await stack.service.query(identity, ask("second question alpha"))
        prompt = "\n".join(str(m.content) for m in stack.synth.calls[-1])
        assert "first question alpha beta gamma delta" in prompt


# ---- checkpoints, rewind fork and replay -------------------------------------------------------


async def two_turns(stack: Stack, identity):
    await stack.seed("doc-a", DOC_TEXT)
    first = await stack.service.query(identity, ask("first question alpha beta gamma delta"))
    second = await stack.service.query(identity, ask("second question alpha beta"))
    return first, second


async def test_list_checkpoints_fork_and_replay_work_on_postgres(
    pg_clean: PgUrls,
    stack_factory: StackFactory,
    caplog: pytest.LogCaptureFixture,
    serde_events: list[SerdeEvent],
):
    caplog.set_level(logging.DEBUG)
    identity = make_identity()
    async with open_saver(pg_clean) as saver:
        stack = stack_factory(saver=saver)
        first, second = await two_turns(stack, identity)
        listing = await stack.service.list_checkpoints(identity, "t1")
        assert len(listing.checkpoints) >= 6
        steps = [c.step for c in listing.checkpoints]
        assert steps == sorted(steps, reverse=True)  # newest first
        after_first = next(
            c
            for c in listing.checkpoints
            if not c.next_nodes and c.question == "first question alpha beta gamma delta"
        )

        forked = await stack.service.rewind(
            identity,
            "t1",
            RewindRequest(checkpoint_id=after_first.checkpoint_id, question="forked alpha beta"),
        )
        assert forked.status is TurnStatus.ANSWERED
        assert forked.trace_id not in (first.trace_id, second.trace_id)
        text = "\n".join(str(m.content) for m in stack.synth.calls[-1])
        assert "first question alpha beta gamma delta" in text
        assert "second question alpha beta" not in text  # the abandoned branch is not in the fork
        head = (await stack.graph.aget_state(stack.config(identity, "t1"))).values
        assert len(head["messages"]) == 4

        listing = await stack.service.list_checkpoints(identity, "t1")
        replay_from = next(c for c in listing.checkpoints if c.next_nodes == ["synthesize"])
        replayed = await stack.service.rewind(
            identity, "t1", RewindRequest(checkpoint_id=replay_from.checkpoint_id)
        )
        assert replayed.status is TurnStatus.ANSWERED
        assert replayed.trace_id not in (first.trace_id, second.trace_id, forked.trace_id)
    no_blocked_records(caplog, serde_events)


async def test_replay_of_the_approval_checkpoint_refires_the_interrupt_on_postgres(
    pg_clean: PgUrls, stack_factory: StackFactory
):
    identity = make_identity()
    async with open_saver(pg_clean) as saver:
        stack = stack_factory(hitl=True, saver=saver)
        await stack.seed("doc-a", DOC_TEXT)
        await stack.service.query(identity, ask(LOW_CONFIDENCE_QUESTION))
        await stack.service.resume(identity, "t1", ResumeRequest(approved=True))
        listing = await stack.service.list_checkpoints(identity, "t1")
        at_approval = next(c for c in listing.checkpoints if c.next_nodes == ["approval"])
        replayed = await stack.service.rewind(
            identity, "t1", RewindRequest(checkpoint_id=at_approval.checkpoint_id)
        )
        assert replayed.status is TurnStatus.AWAITING_APPROVAL
        assert replayed.interrupt is not None


# ---- isolation: same behavior as the in-memory saver ------------------------------------------


async def test_thread_keys_isolate_tenants_and_users_on_postgres(
    pg_clean: PgUrls, stack_factory: StackFactory
):
    owner = make_identity()
    same_tenant_other_user = make_identity(user_id="user-2")
    other_tenant = make_identity(tenant_id="tenant-b", user_id="evil")
    async with open_saver(pg_clean) as saver:
        stack = stack_factory(saver=saver)
        await stack.seed("doc-a", DOC_TEXT)
        await stack.seed("doc-b", DOC_TEXT, tenant_id="tenant-b")
        await stack.service.query(owner, ask("owner secret question alpha"))
        head = (await stack.service.list_checkpoints(owner, "t1")).checkpoints[0]

        for intruder in (same_tenant_other_user, other_tenant):
            with pytest.raises(ThreadNotFoundError):
                await stack.service.list_checkpoints(intruder, "t1")
            with pytest.raises(ThreadNotFoundError):
                await stack.service.resume(intruder, "t1", ResumeRequest(approved=True))
            with pytest.raises(ThreadNotFoundError):
                await stack.service.rewind(
                    intruder, "t1", RewindRequest(checkpoint_id=head.checkpoint_id)
                )
            # the same external thread id is a different, empty thread for the other principal
            mine = await stack.service.query(intruder, ask("fresh question alpha"))
            assert mine.thread_id == "t1"
            prompt = "\n".join(str(m.content) for m in stack.synth.calls[-1])
            assert "owner secret question" not in prompt
        assert (await stack.service.list_checkpoints(owner, "t1")).thread_id == "t1"


async def test_the_stored_thread_ids_are_tenant_and_user_scoped_in_the_database(
    pg_clean: PgUrls, stack_factory: StackFactory
):
    import psycopg

    async with open_saver(pg_clean) as saver:
        stack = stack_factory(saver=saver)
        await stack.seed("doc-a", DOC_TEXT)
        await stack.service.query(make_identity(), ask())
        await stack.service.query(make_identity(tenant_id="tenant-b"), ask())
    with psycopg.connect(pg_clean.admin, autocommit=True) as conn:
        rows = conn.execute("SELECT DISTINCT thread_id FROM langgraph.checkpoints").fetchall()
    thread_ids = {row[0] for row in rows}
    assert len(thread_ids) == 2
    assert all(tid.count(":") == 2 and tid.endswith(":t1") for tid in thread_ids)
    assert {tid.split(":")[0] for tid in thread_ids} == {"tenant-a", "tenant-b"}


# ---- concurrency -------------------------------------------------------------------------------


async def test_five_concurrent_queries_on_different_threads_complete(
    pg_clean: PgUrls, stack_factory: StackFactory
):
    identity = make_identity()
    async with open_saver(pg_clean, checkpoint_pool_max_size=5) as saver:
        stack = stack_factory(saver=saver)
        await stack.seed("doc-a", DOC_TEXT)
        results = await asyncio.gather(
            *(stack.service.query(identity, ask(thread_id=f"thread-{i}")) for i in range(5))
        )
        assert [r.status for r in results] == [TurnStatus.ANSWERED] * 5
        assert {r.thread_id for r in results} == {f"thread-{i}" for i in range(5)}
        for index in range(5):
            listing = await stack.service.list_checkpoints(identity, f"thread-{index}")
            assert listing.checkpoints


# ---- the strict-serializer gate (mandatory: strict mode blocks SILENTLY) ----------------------


def every_state_type() -> dict:
    """One of every message/state type the service puts into (or can read from) graph state."""
    return {
        "messages": [
            HumanMessage(content="hi", id="m1"),
            AIMessage(
                content="answer",
                id="m2",
                tool_calls=[{"name": "t", "args": {"a": 1}, "id": "c1", "type": "tool_call"}],
                usage_metadata={"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
            ),
            AIMessageChunk(content="chunk", id="m3"),
            SystemMessage(content="sys", id="m4"),
            ToolMessage(content="tool", tool_call_id="c1", id="m5"),
            RemoveMessage(id="m1"),
        ],
        "summary": "rolling summary",
        "retrieved": [
            {
                "chunk_id": "doc-a#00000",
                "doc_id": "doc-a",
                "text": "alpha",
                "score": 0.5,
                "classification": "internal",
            }
        ],
        "execution_modes": ["retrieval", "hitl_review"],
        "status": TurnStatus.AWAITING_APPROVAL.value,
        "answer": None,
        "needs_review": True,
        "confidence": 0.25,
        "document": Document(page_content="d", metadata={"k": "v"}),
        "interrupt": Interrupt(value={"kind": "low_confidence_review"}, id="i1"),
        "set": {"a", "b"},
    }


def test_strict_serializer_round_trips_every_state_type_with_no_blocked_record(
    caplog: pytest.LogCaptureFixture, serde_events: list[SerdeEvent]
):
    caplog.set_level(logging.DEBUG)
    serde = build_strict_serde()
    state = every_state_type()

    restored = serde.loads_typed(serde.dumps_typed(state))

    assert restored == state
    command = Command(resume={"approved": True, "edited_question": None})
    back = serde.loads_typed(serde.dumps_typed(command))
    assert isinstance(back, Command) and back.resume == command.resume  # Command has no __eq__
    no_blocked_records(caplog, serde_events)


@dataclass
class NotAllowlisted:
    value: int


def test_strict_serializer_really_blocks_a_type_outside_the_allowlist(
    caplog: pytest.LogCaptureFixture, serde_events: list[SerdeEvent]
):
    """Guards the guard: if the serializer silently became permissive, the gate above would
    still pass for allowlisted types, so prove strict mode is actually on."""
    caplog.set_level(logging.DEBUG)
    serde = build_strict_serde()

    restored = serde.loads_typed(serde.dumps_typed(NotAllowlisted(7)))

    assert restored != NotAllowlisted(7)
    assert any(BLOCKED in r.getMessage() for r in caplog.records)
    assert [e["name"] for e in serde_events if e["kind"] == "msgpack_blocked"] == ["NotAllowlisted"]


async def test_the_saver_the_factory_yields_uses_the_strict_serializer(
    pg_clean: PgUrls, caplog: pytest.LogCaptureFixture, serde_events: list[SerdeEvent]
):
    caplog.set_level(logging.DEBUG)
    async with open_saver(pg_clean) as saver:
        restored = saver.serde.loads_typed(saver.serde.dumps_typed(NotAllowlisted(7)))
        assert restored != NotAllowlisted(7)
        state = every_state_type()
        assert saver.serde.loads_typed(saver.serde.dumps_typed(state)) == state
    blocked = [e for e in serde_events if e["kind"] == "msgpack_blocked"]
    assert [e["name"] for e in blocked] == ["NotAllowlisted"]  # only the deliberate one
    assert sum(BLOCKED in r.getMessage() for r in caplog.records) == 1


async def test_state_with_every_type_persists_and_reads_back_through_postgres(
    pg_clean: PgUrls,
    stack_factory: StackFactory,
    caplog: pytest.LogCaptureFixture,
    serde_events: list[SerdeEvent],
):
    caplog.set_level(logging.DEBUG)
    identity = make_identity()
    async with open_saver(pg_clean) as saver:
        stack = stack_factory(saver=saver)
        await stack.seed("doc-a", DOC_TEXT)
        await stack.service.query(identity, ask())  # state holds retrieved chunks + messages
        await stack.seed_pairs(identity, "t2", 2)
        snapshot = await stack.graph.aget_state(stack.config(identity, "t2"))
        assert [type(m).__name__ for m in snapshot.values["messages"]] == [
            "HumanMessage",
            "AIMessage",
        ] * 2
        head = await stack.graph.aget_state(stack.config(identity, "t1"))
        assert head.values["retrieved"] and head.values["retrieved"][0]["doc_id"] == "doc-a"
    no_blocked_records(caplog, serde_events)


# ---- unhappy paths -----------------------------------------------------------------------------


async def test_exhausted_pool_times_out_with_a_typed_pool_error(pg_clean: PgUrls):
    settings = pg_settings(
        pg_clean, checkpoint_pool_min_size=1, checkpoint_pool_max_size=1
    ).model_copy(update={"db_pool_timeout_seconds": 0.5})
    async with PostgresCheckpointerFactory(settings).open() as saver:
        config = thread_config(make_identity(), "t1")
        async with saver.conn.connection():  # type: ignore[attr-defined]
            with pytest.raises(PoolTimeout):
                await saver.aget_tuple(config)
        assert await saver.aget_tuple(config) is None  # the pool recovered


async def test_pool_is_closed_when_the_context_exits(pg_clean: PgUrls):
    async with open_saver(pg_clean) as saver:
        pool = saver.conn  # type: ignore[attr-defined]
        assert not pool.closed
    assert pool.closed


async def test_pool_is_closed_when_the_body_raises(pg_clean: PgUrls):
    pool = None
    with pytest.raises(RuntimeError, match="boom"):
        async with open_saver(pg_clean) as saver:
            pool = saver.conn  # type: ignore[attr-defined]
            raise RuntimeError("boom")
    assert pool is not None and pool.closed


async def test_an_empty_search_path_schema_refuses_as_not_migrated(pg_clean: PgUrls):
    factory = PostgresCheckpointerFactory(pg_settings(pg_clean), schema="public")
    with pytest.raises(ConfigurationError, match="run rag-migrate"):
        async with factory.open():
            pytest.fail("must not yield")


async def test_a_database_behind_the_expected_version_is_refused(pg_clean: PgUrls):
    default = PostgresCheckpointerFactory(pg_settings(pg_clean))
    expected = default._expected_version
    factory = PostgresCheckpointerFactory(pg_settings(pg_clean), expected_version=expected + 1)
    with pytest.raises(ConfigurationError, match="run rag-migrate"):
        async with factory.open():
            pytest.fail("must not yield")


async def test_a_database_ahead_of_the_build_warns_and_still_opens(
    pg_clean: PgUrls, caplog: pytest.LogCaptureFixture, serde_events: list[SerdeEvent]
):
    expected = PostgresCheckpointerFactory(pg_settings(pg_clean))._expected_version
    factory = PostgresCheckpointerFactory(pg_settings(pg_clean), expected_version=expected - 1)
    with caplog.at_level(logging.WARNING):
        async with factory.open() as saver:
            assert await saver.aget_tuple(thread_config(make_identity(), "t1")) is None
    assert any("ahead of this build" in r.getMessage() for r in caplog.records)


async def test_runtime_never_creates_tables(pg_clean: PgUrls):
    """No setup() at runtime: the app role cannot CREATE in the checkpointer schema."""
    import psycopg

    async with open_saver(pg_clean) as saver:
        pool = saver.conn  # type: ignore[attr-defined]
        async with pool.connection() as conn:
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                await conn.execute("CREATE TABLE langgraph.should_not_exist (x int)")


def test_rows_are_read_by_key_so_dict_row_is_in_force(
    pg_clean: PgUrls,
):
    async def probe() -> object:
        async with open_saver(pg_clean) as saver:
            async with saver.conn.connection() as conn:  # type: ignore[attr-defined]
                cursor = await conn.execute("SELECT max(v) AS v FROM checkpoint_migrations")
                return await cursor.fetchone()

    row = asyncio.run(probe())
    assert isinstance(row, dict) and row["v"] is not None
