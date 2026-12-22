"""A process killed with SIGKILL in the middle of a document upsert leaves no trace of it, in the
document tables or in its ingest job."""

import asyncio
import json
import signal
import sys
from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import IngestJob, JobStatus
from rag_harness_service.repositories.postgres.database import PostgresDatabase
from rag_harness_service.repositories.postgres.jobs import PostgresJobRepository
from rag_harness_service.repositories.postgres.vector import PostgresVectorRepository
from tests.authzhelpers import scope_allowing
from tests.pg.ingest_helpers import (
    DOC,
    EMPTY,
    MODEL,
    TENANT,
    WAIT_S,
    build,
    expected,
    snapshot,
    upsert,
)
from tests.pgtest import PROJECT_ROOT, PgUrls

pytestmark = pytest.mark.postgres

LOCK_KEY = f"doc:{TENANT}:{DOC}"
TRY_LOCK = "SELECT pg_try_advisory_xact_lock(hashtextextended(%s, 0))"
TAKE_LOCK = "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))"
LOW = frozenset({Classification.PUBLIC, Classification.INTERNAL})


async def kill_mid_upsert(
    urls: PgUrls, version: int, stop_at: str, *mutant: str
) -> tuple[dict[str, int], bool, dict[str, Any]]:
    """Start the child, wait for it to report from inside its transaction, SIGKILL it. Returns what
    the child's transaction saw and, taken just before the kill, whether the document lock was held
    and what everyone else could see."""
    child = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "tests.pg.upsert_crash_child",
        str(version),
        stop_at,
        *mutant,
        cwd=PROJECT_ROOT,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert child.stdin and child.stdout and child.stderr
    try:
        child.stdin.write(f"{urls.app}\n".encode())
        line = await asyncio.wait_for(child.stdout.readline(), 30)
        if not line:
            pytest.fail((await child.stderr.read()).decode()[-2000:])
        with psycopg.connect(urls.app) as other:
            row = other.execute(TRY_LOCK, (LOCK_KEY,)).fetchone()
            held = row == (False,)
        outside = snapshot(urls.admin)
    finally:
        if child.returncode is None:
            child.kill()
        await asyncio.wait_for(child.wait(), WAIT_S)
    assert child.returncode == -signal.SIGKILL
    return json.loads(line), held, outside


def wait_for_lock_release(urls: PgUrls) -> None:
    """Returns once the server has ended the dead client's transaction; bounded by lock_timeout."""
    with psycopg.connect(urls.app) as conn:
        conn.execute(f"SET LOCAL lock_timeout = '{int(WAIT_S)}s'")
        conn.execute(TAKE_LOCK, (LOCK_KEY,))


async def searchable_texts(db: PostgresDatabase) -> set[str]:
    hits = await PostgresVectorRepository(db).search(
        TENANT,
        build(1)[0][0].embedding,
        embedding_model=MODEL,
        scope=scope_allowing(TENANT, LOW),
        top_k=10,
    )
    return {hit.chunk.text for hit in hits}


@pytest.mark.parametrize("stop_at", ["before-postings", "before-commit"])
@pytest.mark.parametrize("previous", [None, 1], ids=["first-ingest", "replacement"])
async def test_sigkill_mid_upsert_leaves_the_previous_state_and_a_retry_succeeds(
    pg_clean: PgUrls, pg_db: PostgresDatabase, previous: int | None, stop_at: str
) -> None:
    repo = PostgresVectorRepository(pg_db)
    before = EMPTY
    if previous is not None:
        await upsert(repo, previous)
        before = expected(previous)

    seen, lock_held, outside = await kill_mid_upsert(pg_clean, 2, stop_at)

    # The child really was part way through: its rows existed for it, and for nobody else.
    assert (seen["documents"], seen["chunks"], seen["parents"]) == (1, 3, 1)
    assert (seen["terms"] > 0) is (stop_at == "before-commit")
    assert lock_held
    assert outside == before

    wait_for_lock_release(pg_clean)
    assert snapshot(pg_clean.admin) == before
    wanted = set() if previous is None else {c.text for c in build(previous)[0]}
    assert await searchable_texts(pg_db) == wanted

    assert await upsert(repo, 2) == 3
    assert snapshot(pg_clean.admin) == expected(2)


async def test_sigkill_after_the_job_was_completed_leaves_it_active_and_nothing_stored(
    pg_clean: PgUrls, pg_db: PostgresDatabase
) -> None:
    jobs = PostgresJobRepository(pg_db)
    now = datetime.now(UTC)
    await jobs.create(
        IngestJob(
            job_id="j1",
            tenant_id=TENANT,
            user_id="alice",
            doc_id=DOC,
            source_name="v2.md",
            classification=Classification.INTERNAL,
            status=JobStatus.RUNNING,
            created_at=now,
            updated_at=now,
        )
    )

    await kill_mid_upsert(pg_clean, 2, "after-completion", "-", "j1")

    wait_for_lock_release(pg_clean)
    assert snapshot(pg_clean.admin) == EMPTY
    assert (await jobs.get(TENANT, "j1")).status is JobStatus.RUNNING

    await upsert(PostgresVectorRepository(pg_db), 2, job_id="j1")
    assert snapshot(pg_clean.admin) == expected(2)
    assert (await jobs.get(TENANT, "j1")).status is JobStatus.COMPLETED


async def test_mutant_without_a_transaction_leaves_a_partial_document(pg_clean: PgUrls) -> None:
    """Proof that the test above can fail: commit per statement, then the same kill."""
    await kill_mid_upsert(pg_clean, 2, "before-postings", "no-transaction")
    left = snapshot(pg_clean.admin)
    assert left != EMPTY
    assert left["chunks"] == expected(2)["chunks"]
    assert left["terms"] == []  # chunks that keyword search can never find
