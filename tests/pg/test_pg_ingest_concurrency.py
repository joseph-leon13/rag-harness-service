"""Writers of one document, with the interleaving forced: the first is held just before COMMIT, the
second is observed waiting in the server's lock table, then the first is released."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import pytest
from psycopg import IsolationLevel, errors
from psycopg.rows import dict_row

from rag_harness_service.repositories.postgres import vector
from rag_harness_service.repositories.postgres.database import PostgresDatabase
from rag_harness_service.repositories.postgres.vector import PostgresVectorRepository
from tests.pg.ingest_helpers import (
    DOC,
    EMPTY,
    TENANT,
    WAIT_S,
    Gate,
    PausingDatabase,
    expected,
    snapshot,
    upsert,
    wait_until_lock_waiter,
)
from tests.pgtest import PgUrls

pytestmark = pytest.mark.postgres

Write = Callable[..., Awaitable[int]]


def replace(version: int) -> Write:
    return lambda repo, guard=None: upsert(repo, version, guard=guard)


def delete() -> Write:
    return lambda repo, guard=None: repo.delete_document(TENANT, DOC, guard=guard)


async def interleave(
    db: Any, admin_url: str, first: Write, second: Write
) -> tuple[list[int], list[Any], set[str]]:
    """Run `first` up to its COMMIT, start `second`, wait until it is stuck, release `first`.
    Returns both results, the rows `second`'s guard was shown, and what it waited on."""
    gate, seen = Gate(), []
    one = asyncio.create_task(first(PostgresVectorRepository(PausingDatabase(db, gate))))
    two = None
    try:
        await asyncio.wait_for(gate.reached.wait(), WAIT_S)
        two = asyncio.create_task(second(PostgresVectorRepository(db), guard=seen.append))
        waited_on = await wait_until_lock_waiter(admin_url)
        gate.release.set()
        async with asyncio.timeout(WAIT_S):
            return [await one, await two], seen, waited_on
    finally:
        gate.release.set()
        await asyncio.gather(*[t for t in (one, two) if t], return_exceptions=True)


# (version already stored, first writer, second writer, final version, the second writer's result,
# the chunk count its guard must be shown: the first writer's committed state)
CASES = {
    "replace-then-delete": (1, replace(2), delete(), None, 3, 3),
    "replace-then-replace": (1, replace(2), replace(3), 3, 4, 3),
    "replace-then-shorter-replace": (1, replace(3), replace(2), 2, 3, 4),
    "delete-then-replace": (1, delete(), replace(2), 2, 3, None),
    "first-ingest-then-delete": (None, replace(1), delete(), None, 2, 2),
    "first-ingest-then-first-ingest": (None, replace(1), replace(2), 2, 3, 2),
}


@pytest.mark.parametrize("case", CASES)
async def test_concurrent_writers_end_in_one_whole_version(
    pg_clean: PgUrls, pg_db: PostgresDatabase, case: str
) -> None:
    stored, first, second, final, result, shown = CASES[case]
    if stored is not None:
        await upsert(PostgresVectorRepository(pg_db), stored)

    results, seen, waited_on = await interleave(pg_db, pg_clean.admin, first, second)

    assert waited_on == {"advisory"}  # serialized on the document lock, and no deadlock
    assert results[1] == result
    assert [None if row is None else row.chunk_count for row in seen] == [shown]
    assert snapshot(pg_clean.admin) == (EMPTY if final is None else expected(final))


async def test_the_isolation_level_in_force_is_read_committed(pg_db: PostgresDatabase) -> None:
    """Nothing in the code sets it: this is the server's default, which the guard relies on."""
    async with pg_db.tenant_tx(TENANT) as cur:
        await cur.execute("SELECT current_setting('transaction_isolation') AS level")
        assert (await cur.fetchone())["level"] == "read committed"


async def test_mutant_without_the_lock_shows_the_guard_a_stale_row(
    pg_clean: PgUrls, pg_db: PostgresDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the lock the second first-ingest is told the document does not exist, so an
    ownership check passes and it overwrites the first. The unique index still orders the rows."""
    monkeypatch.setattr(vector, "_LOCK_SQL", "SELECT %s::text")
    _, seen, waited_on = await interleave(pg_db, pg_clean.admin, replace(1), replace(2))
    assert seen == [None]  # the real code shows it version 1 (asserted above)
    assert "advisory" not in waited_on
    assert snapshot(pg_clean.admin) == expected(2)


class RepeatableReadDatabase:
    """MUTANT: tenant_tx at REPEATABLE READ."""

    def __init__(self, inner: PostgresDatabase) -> None:
        self._inner = inner

    @asynccontextmanager
    async def tenant_tx(self, tenant_id: str) -> AsyncIterator[Any]:
        async with self._inner.pool.connection() as conn:
            await conn.set_isolation_level(IsolationLevel.REPEATABLE_READ)
            try:
                async with conn.transaction(), conn.cursor(row_factory=dict_row) as cur:
                    await cur.execute("SELECT set_config('app.tenant_id', %s, true)", (tenant_id,))
                    yield cur
            finally:
                await conn.set_isolation_level(None)


async def test_mutant_at_repeatable_read_reads_the_guarded_row_from_an_old_snapshot(
    pg_clean: PgUrls, pg_db: PostgresDatabase
) -> None:
    """The snapshot is taken before the lock is granted, so the lock no longer makes the row read
    current; the write then fails with a serialization error."""
    seen: list[Any] = []

    async def second(repo: Any, guard: Any = None) -> int:
        stale = PostgresVectorRepository(RepeatableReadDatabase(pg_db))
        return await upsert(stale, 2, guard=seen.append)

    with pytest.raises(errors.SerializationFailure):
        await interleave(pg_db, pg_clean.admin, replace(1), second)
    assert seen == [None]
    assert snapshot(pg_clean.admin) == expected(1)
