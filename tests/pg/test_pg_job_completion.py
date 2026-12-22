"""The document write and its job's completion are one transaction, against the other writers of
the job row (a second worker, the heartbeat, claim and sweep) and against a lost commit reply."""

import asyncio
import dataclasses
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import psycopg
import pytest
from psycopg import OperationalError

from rag_harness_service.core.resilience import BreakerRegistry
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.models.domain import IngestJob, JobStatus
from rag_harness_service.repositories.base import INGEST_INTERRUPTED_ERROR
from rag_harness_service.repositories.postgres.database import PostgresDatabase
from rag_harness_service.repositories.postgres.jobs import PostgresJobRepository
from rag_harness_service.repositories.postgres.uploads import PostgresBlobStore
from rag_harness_service.repositories.postgres.vector import PostgresVectorRepository
from rag_harness_service.services import ingestion as ingestion_module
from rag_harness_service.services.ingestion import IngestionService
from tests.authzhelpers import default_engine
from tests.fakes import FakeModelProvider, HashingEmbeddings, make_settings
from tests.pg.ingest_helpers import (
    DOC,
    OWNER,
    TENANT,
    WAIT_S,
    Gate,
    PausedBeforeWrite,
    PausingDatabase,
    snapshot,
    wait_until_lock_waiter,
)
from tests.pgtest import PgUrls

pytestmark = pytest.mark.postgres

ALICE = Identity(tenant_id=TENANT, user_id=OWNER, clearance=Classification.CONFIDENTIAL)
CONTENT = b"compressor E1333 lives in bin A-80-27"


@pytest.fixture
def outcomes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []
    monkeypatch.setattr(ingestion_module, "count_ingest_job", seen.append)
    return seen


async def no_sleep(_: float) -> None:
    return None


def service(
    db: PostgresDatabase,
    *,
    vectors: Any = None,
    jobs: PostgresJobRepository | None = None,
    **settings: Any,
) -> IngestionService:
    return IngestionService(
        policy=default_engine(),
        settings=make_settings(chunk_size=300, chunk_overlap=30, **settings),
        vectors=vectors or PostgresVectorRepository(db),
        jobs=jobs or PostgresJobRepository(db),
        blobs=PostgresBlobStore(db),
        models=FakeModelProvider(embeddings=HashingEmbeddings()),
        breakers=BreakerRegistry(failure_threshold=5, reset_timeout_s=30),
        sleep=no_sleep,
    )


async def submit(target: IngestionService) -> IngestJob:
    return await target.submit(
        ALICE,
        filename="notes.txt",
        content=CONTENT,
        classification=Classification.INTERNAL,
        doc_id=DOC,
    )


async def stored(db: PostgresDatabase, job: IngestJob) -> IngestJob:
    found = await PostgresJobRepository(db).get(TENANT, job.job_id)
    assert found is not None
    return found


# ---- the reply to the COMMIT is lost ----------------------------------------------------------


class WatchedCursor:
    """The real cursor, remembering the statements run on it."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.queries: list[str] = []

    async def execute(self, query: str, *args: Any, **kwargs: Any) -> Any:
        self.queries.append(query)
        return await self._inner.execute(query, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class LosesTheCommitReply:
    """The transaction that completed the job commits, then fails as a dropped connection would."""

    def __init__(self, inner: PostgresDatabase) -> None:
        self._inner = inner
        self.lost = 0

    @asynccontextmanager
    async def tenant_tx(self, tenant_id: str) -> AsyncIterator[Any]:
        async with self._inner.tenant_tx(tenant_id) as cur:
            watched = WatchedCursor(cur)
            yield watched
        if any(query.startswith("UPDATE rag.ingest_jobs") for query in watched.queries):
            self.lost += 1
            raise OperationalError("server closed the connection unexpectedly")


@pytest.mark.parametrize("attempts", [1, 3], ids=["no-retry-left", "retried"])
async def test_a_lost_commit_reply_reports_the_job_completed_never_failed(
    pg_clean: PgUrls,
    pg_db: PostgresDatabase,
    outcomes: list[str],
    caplog: pytest.LogCaptureFixture,
    attempts: int,
) -> None:
    database = LosesTheCommitReply(pg_db)
    worker = service(
        pg_db, vectors=PostgresVectorRepository(database), ingest_retry_max_attempts=attempts
    )

    job = await submit(worker)
    await asyncio.wait_for(worker.wait_idle(), WAIT_S)

    assert database.lost == 1
    assert outcomes == ["completed"]
    done = await stored(pg_db, job)
    assert (done.status, done.error, done.chunk_count) == (JobStatus.COMPLETED, None, 1)
    assert len(snapshot(pg_clean.admin)["chunks"]) == 1
    assert await PostgresBlobStore(pg_db).get(TENANT, job.job_id) is None
    assert not [r for r in caplog.records if r.levelname == "ERROR"]


class UnreadableOnce(PostgresJobRepository):
    failed = False

    async def get(self, tenant_id: str, job_id: str) -> IngestJob | None:
        if not self.failed:
            self.failed = True
            raise OperationalError("still unreachable")
        return await super().get(tenant_id, job_id)


@pytest.mark.parametrize("attempts", [1, 3], ids=["no-retry-left", "retried"])
async def test_a_lost_reply_and_an_unreadable_job_leaves_it_for_recovery(
    pg_clean: PgUrls, pg_db: PostgresDatabase, outcomes: list[str], attempts: int
) -> None:
    worker = service(
        pg_db,
        vectors=PostgresVectorRepository(LosesTheCommitReply(pg_db)),
        jobs=UnreadableOnce(pg_db),
        ingest_retry_max_attempts=attempts,
    )

    job = await submit(worker)
    await asyncio.wait_for(worker.wait_idle(), WAIT_S)

    assert outcomes == ["left_for_recovery"]
    assert (await stored(pg_db, job)).status is JobStatus.COMPLETED
    assert await PostgresBlobStore(pg_db).get(TENANT, job.job_id) is not None  # for the sweep


class StaleOnce(PostgresJobRepository):
    """The first read answers as if the commit were not visible yet."""

    stale = True

    async def get(self, tenant_id: str, job_id: str) -> IngestJob | None:
        found = await super().get(tenant_id, job_id)
        if self.stale and found is not None:
            self.stale = False
            return dataclasses.replace(found, status=JobStatus.RUNNING)
        return found


async def test_a_job_completed_after_the_read_is_still_not_marked_failed(
    pg_clean: PgUrls, pg_db: PostgresDatabase, outcomes: list[str]
) -> None:
    worker = service(
        pg_db,
        vectors=PostgresVectorRepository(LosesTheCommitReply(pg_db)),
        jobs=StaleOnce(pg_db),
        ingest_retry_max_attempts=1,
    )

    job = await submit(worker)
    await asyncio.wait_for(worker.wait_idle(), WAIT_S)

    assert outcomes == ["completed"]
    done = await stored(pg_db, job)
    assert (done.status, done.error) == (JobStatus.COMPLETED, None)


# ---- a second worker, the heartbeat, claim and the sweep --------------------------------------


def gated(db: PostgresDatabase, before: Gate, commit: Gate) -> PausedBeforeWrite:
    """Pauses before the write transaction, and again before its commit."""
    writes = PostgresVectorRepository(PausingDatabase(db, commit))
    return PausedBeforeWrite(writes, before, reads=PostgresVectorRepository(db))


def age_leases(urls: PgUrls) -> None:
    with psycopg.connect(urls.admin, autocommit=True) as conn:
        conn.execute("UPDATE rag.ingest_jobs SET lease_at = now() - interval '1 hour'")


async def test_two_workers_in_the_write_at_once_commit_the_document_once(
    pg_clean: PgUrls, pg_db: PostgresDatabase, outcomes: list[str]
) -> None:
    before, commit, late = Gate(), Gate(), Gate()
    first = service(pg_db, vectors=gated(pg_db, before, commit))
    job = await submit(first)
    await asyncio.wait_for(before.reached.wait(), WAIT_S)
    # the second worker marks the job running and embeds before the first one locks anything
    second = service(pg_db, vectors=PausedBeforeWrite(PostgresVectorRepository(pg_db), late))
    # (its bytes differ only so that a second write would show)
    second._start(ALICE, job, b"written twice", "text/plain", "embed")
    await asyncio.wait_for(late.reached.wait(), WAIT_S)
    before.release.set()
    await asyncio.wait_for(commit.reached.wait(), WAIT_S)
    late.release.set()
    assert await wait_until_lock_waiter(pg_clean.admin) == {"advisory"}

    commit.release.set()
    await asyncio.wait_for(first.wait_idle(), WAIT_S)
    await asyncio.wait_for(second.wait_idle(), WAIT_S)

    assert outcomes == ["completed", "completed"]
    assert (await stored(pg_db, job)).status is JobStatus.COMPLETED
    chunks = snapshot(pg_clean.admin)["chunks"]
    assert len(chunks) == 1 and "written twice" not in str(chunks)


async def test_heartbeat_claim_and_sweep_during_the_write_do_not_deadlock_or_fail_the_job(
    pg_clean: PgUrls, pg_db: PostgresDatabase
) -> None:
    before, commit = Gate(), Gate()
    worker = service(pg_db, vectors=gated(pg_db, before, commit))
    job = await submit(worker)
    await asyncio.wait_for(before.reached.wait(), WAIT_S)
    age_leases(pg_clean)  # the committed row is stale; only the open transaction renews it
    before.release.set()
    await asyncio.wait_for(commit.reached.wait(), WAIT_S)
    jobs = PostgresJobRepository(pg_db)
    # claim skips the locked row; the sweep and the heartbeat wait for it
    assert await jobs.claim_stale(lease_seconds=300, max_recoveries=2, limit=10) == []
    sweep = asyncio.create_task(jobs.fail_stale(lease_seconds=300))
    await wait_until_lock_waiter(pg_clean.admin)
    heartbeat = asyncio.create_task(jobs.heartbeat([(TENANT, job.job_id)]))
    await wait_until_lock_waiter(pg_clean.admin, waiters=2)

    commit.release.set()

    assert await asyncio.wait_for(sweep, WAIT_S) == 0
    await asyncio.wait_for(heartbeat, WAIT_S)
    await asyncio.wait_for(worker.wait_idle(), WAIT_S)
    assert (await stored(pg_db, job)).status is JobStatus.COMPLETED


async def test_a_job_swept_before_the_write_stores_nothing_and_stays_failed(
    pg_clean: PgUrls, pg_db: PostgresDatabase, outcomes: list[str]
) -> None:
    before, commit = Gate(), Gate()
    commit.release.set()
    worker = service(pg_db, vectors=gated(pg_db, before, commit))
    job = await submit(worker)
    await asyncio.wait_for(before.reached.wait(), WAIT_S)
    age_leases(pg_clean)
    assert await PostgresJobRepository(pg_db).fail_stale(lease_seconds=300) == 1

    before.release.set()
    await asyncio.wait_for(worker.wait_idle(), WAIT_S)

    assert outcomes == ["failed"]
    done = await stored(pg_db, job)
    assert (done.status, done.error) == (JobStatus.FAILED, INGEST_INTERRUPTED_ERROR)
    assert snapshot(pg_clean.admin)["documents"] == []


async def test_a_late_running_write_cannot_reopen_a_finished_job(
    pg_clean: PgUrls, pg_db: PostgresDatabase, outcomes: list[str]
) -> None:
    first = service(pg_db)
    job = await submit(first)
    await asyncio.wait_for(first.wait_idle(), WAIT_S)
    done = await stored(pg_db, job)
    once = snapshot(pg_clean.admin)
    # a worker that claimed the job before it completed, only now reaching its first write
    late = service(pg_db)
    late._start(ALICE, job, b"other bytes", "text/plain", "embed")

    await asyncio.wait_for(late.wait_idle(), WAIT_S)

    assert outcomes == ["completed", "completed"]
    assert await stored(pg_db, job) == done
    assert snapshot(pg_clean.admin) == once
