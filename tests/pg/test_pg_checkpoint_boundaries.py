"""Where the atomic unit ends for a conversation: the checkpoint and the trace are separate."""

from typing import Any

import psycopg
import pytest

from rag_harness_service.harness.context import thread_config
from rag_harness_service.schemas.rag import QueryRequest
from tests.harness.conftest import (
    DOC_TEXT,
    HIGH_CONFIDENCE_QUESTION,
    StackFactory,
    make_identity,
    stack_factory,  # noqa: F401  (fixture)
)
from tests.harness.test_harness_pg_checkpointer import open_saver
from tests.pgtest import PgUrls

pytestmark = pytest.mark.postgres


async def test_an_answer_stays_checkpointed_when_its_trace_cannot_be_saved(
    pg_clean: PgUrls,
    stack_factory: StackFactory,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identity = make_identity()
    async with open_saver(pg_clean) as saver:
        stack = stack_factory(saver=saver)
        await stack.seed("doc-a", DOC_TEXT)

        async def failing_save(record: Any) -> None:
            raise ConnectionError("trace store unavailable")

        monkeypatch.setattr(stack.traces, "save", failing_save)
        with pytest.raises(ConnectionError):
            await stack.service.query(
                identity, QueryRequest(question=HIGH_CONFIDENCE_QUESTION, thread_id="t1")
            )

        values = (await stack.graph.aget_state(thread_config(identity, "t1"))).values
        assert values["answer"]
        assert values["source_doc_ids"] == ["doc-a"]
        assert await stack.traces.list_for_thread(identity.tenant_id, "t1") == []


async def test_one_checkpoint_write_stores_its_values_and_its_row_together(
    pg_clean: PgUrls,
) -> None:
    """The saver inserts large values first and the checkpoint row second. The row is made to fail
    on the server (jsonb refuses U+0000); the values must not survive it."""
    checkpoint: Any = {
        "v": 4,
        "id": "c1",
        "ts": "2026-01-01T00:00:00+00:00",
        "channel_values": {"messages": ["an answer"], "answer": "bad\x00"},
        "channel_versions": {"messages": "1"},
        "versions_seen": {},
    }
    config: Any = {"configurable": {"thread_id": "atomic", "checkpoint_ns": ""}}
    async with open_saver(pg_clean) as saver:
        with pytest.raises(psycopg.DataError):
            await saver.aput(config, checkpoint, {}, {"messages": "1"})
    with psycopg.connect(pg_clean.admin) as conn:
        for table in ("checkpoints", "checkpoint_blobs"):
            sql = f"SELECT count(*) FROM langgraph.{table} WHERE thread_id = 'atomic'"
            assert conn.execute(sql).fetchone() == (0,), table
