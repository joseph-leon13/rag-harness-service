"""Ingest is at least once, but the document write completes its job in the same transaction: a job
whose document committed is never run again.

The mutant completes the job in a second transaction. The same scenarios then bring the replay
defects back."""

import asyncio
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest

from rag_harness_service.core.resilience import BreakerRegistry
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.models.domain import IngestJob, JobStatus
from rag_harness_service.repositories.postgres.database import PostgresDatabase
from rag_harness_service.repositories.postgres.jobs import PostgresJobRepository
from rag_harness_service.repositories.postgres.uploads import PostgresBlobStore
from rag_harness_service.repositories.postgres.vector import PostgresVectorRepository
from rag_harness_service.services.documents import DocumentService
from rag_harness_service.services.ingestion import IngestionService
from rag_harness_service.services.job_maintenance import JobMaintenance
from tests.authzhelpers import default_engine
from tests.fakes import FakeModelProvider, HashingEmbeddings, make_settings
from tests.pg.ingest_helpers import (
    DOC,
    OWNER,
    PROFILE,
    TENANT,
    WAIT_S,
    Gate,
    PausedBeforeWrite,
    snapshot,
)
from tests.pgtest import PgUrls

pytestmark = pytest.mark.postgres

ALICE = Identity(tenant_id=TENANT, user_id=OWNER, clearance=Classification.CONFIDENTIAL)
ADMIN = Identity(
    tenant_id=TENANT,
    user_id=OWNER,
    clearance=Classification.CONFIDENTIAL,
    roles=frozenset({"admin"}),
)
V1 = b"# Parts\n\n| part | bin |\n| --- | --- |\n| E1333 compressor | A-80-27 |\n"
V2 = b"# Parts\n\n| part | bin |\n| --- | --- |\n| E1334 washer | B-11-02 |\n"


class SeparateCompletion(PostgresVectorRepository):
    """MUTANT: the document commits first, the job is completed in a second transaction. With a
    `gate`, the process stops between the two."""

    def __init__(self, db: PostgresDatabase, gate: Gate | None = None) -> None:
        super().__init__(db)
        self._jobs, self._gate = PostgresJobRepository(db), gate

    async def upsert_document(
        self, tenant_id: str, doc_id: str, chunks: Any, *, job_id: str | None = None, **kw: Any
    ) -> int:
        count = await super().upsert_document(tenant_id, doc_id, chunks, **kw)
        if job_id is None:
            return count
        if self._gate is not None:
            self._gate.reached.set()
            await asyncio.Event().wait()  # until aclose() cancels the job
        await self._jobs.update(tenant_id, job_id, status=JobStatus.COMPLETED, chunk_count=count)
        return count


class UploadsNeverDeleted(PostgresBlobStore):
    """The process stops after the commit, before it deletes the upload."""

    def __init__(self, db: PostgresDatabase, gate: Gate) -> None:
        super().__init__(db)
        self._gate = gate

    async def delete(self, tenant_id: str, job_id: str) -> bool:
        self._gate.reached.set()
        await asyncio.Event().wait()
        return False


def service(
    db: PostgresDatabase,
    *,
    vectors: Any = None,
    blobs: PostgresBlobStore | None = None,
    **kwargs: Any,
) -> IngestionService:
    return IngestionService(
        policy=default_engine(),
        settings=make_settings(chunk_size=300, chunk_overlap=30),
        vectors=vectors or PostgresVectorRepository(db),
        jobs=PostgresJobRepository(db),
        blobs=blobs or PostgresBlobStore(db),
        models=FakeModelProvider(embeddings=HashingEmbeddings()),
        breakers=BreakerRegistry(failure_threshold=5, reset_timeout_s=30),
        profile=PROFILE,
        **kwargs,
    )


async def submit(target: IngestionService, who: Identity, content: bytes) -> IngestJob:
    return await target.submit(
        who,
        filename="parts.md",
        content=content,
        classification=Classification.INTERNAL,
        doc_id=DOC,
    )


async def ingest_then_crash(
    db: PostgresDatabase, who: Identity = ALICE, *, separate: bool = False
) -> IngestJob:
    """One ingest whose process dies right after the document committed."""
    gate = Gate()
    if separate:
        first = service(db, vectors=SeparateCompletion(db, gate))
    else:
        first = service(db, blobs=UploadsNeverDeleted(db, gate))
    job = await submit(first, who, V1)
    await asyncio.wait_for(gate.reached.wait(), WAIT_S)
    await first.aclose()
    return job


async def recover(
    db: PostgresDatabase, urls: PgUrls, job: IngestJob, *, separate: bool = False, **kwargs: Any
) -> tuple[IngestJob, int]:
    """What a restarted worker does once the lease has lapsed; returns (job, jobs re-run)."""
    jobs = PostgresJobRepository(db)
    if separate:
        kwargs["vectors"] = SeparateCompletion(db)
    worker = service(db, **kwargs)
    with psycopg.connect(urls.admin, autocommit=True) as conn:
        conn.execute("UPDATE rag.ingest_jobs SET lease_at = now() - interval '1 hour'")
    maintenance = JobMaintenance(
        jobs=jobs,
        active_jobs=lambda: [],
        resume=worker.resume,
        lease_seconds=300.0,
        heartbeat_seconds=3600.0,
    )
    _, claimed, _ = await maintenance.run_once()
    await asyncio.wait_for(worker.wait_idle(), WAIT_S)
    done = await jobs.get(TENANT, job.job_id)
    assert done is not None
    return done, claimed


async def test_a_committed_document_has_a_completed_job_that_is_never_run_again(
    pg_clean: PgUrls, pg_db: PostgresDatabase
) -> None:
    job = await ingest_then_crash(pg_db)
    once = snapshot(pg_clean.admin)
    assert all(once.values())  # document, chunks, parents, terms and identifiers all present
    interrupted = await PostgresJobRepository(pg_db).get(TENANT, job.job_id)
    assert interrupted is not None
    assert (interrupted.status, interrupted.chunk_count) == (
        JobStatus.COMPLETED,
        len(once["chunks"]),
    )
    assert await PostgresBlobStore(pg_db).get(TENANT, job.job_id) is not None

    done, claimed = await recover(pg_db, pg_clean, job)

    assert (claimed, done) == (0, interrupted)
    assert snapshot(pg_clean.admin) == once
    assert await PostgresBlobStore(pg_db).get(TENANT, job.job_id) is None  # the sweep's work


# ---- what a second run would have damaged ------------------------------------------------------


async def deleted_document_stays_deleted(db: PostgresDatabase, urls: PgUrls, sep: bool) -> None:
    job = await ingest_then_crash(db, separate=sep)
    documents = DocumentService(vectors=PostgresVectorRepository(db), policy=default_engine())
    await documents.delete(ALICE, DOC)

    await recover(db, urls, job, separate=sep)

    assert snapshot(urls.admin)["documents"] == [], "DEFECT: the deleted document is back"


async def newer_upload_is_kept(db: PostgresDatabase, urls: PgUrls, sep: bool) -> None:
    job = await ingest_then_crash(db, separate=sep)
    newer = service(db)
    await submit(newer, ALICE, V2)
    await asyncio.wait_for(newer.wait_idle(), WAIT_S)
    latest = snapshot(urls.admin)
    if "E1334" not in str(latest["chunks"]):
        pytest.fail("the newer upload did not land")

    await recover(db, urls, job, separate=sep)

    assert snapshot(urls.admin) == latest, "DEFECT: the newer upload was overwritten"


async def reclassification_is_kept(db: PostgresDatabase, urls: PgUrls, sep: bool) -> None:
    job = await ingest_then_crash(db, ADMIN, separate=sep)
    documents = DocumentService(vectors=PostgresVectorRepository(db), policy=default_engine())
    await documents.reclassify(ADMIN, DOC, Classification.CONFIDENTIAL)

    await recover(db, urls, job, separate=sep)

    level = snapshot(urls.admin)["documents"][0][3]
    assert level == "confidential", "DEFECT: the reclassification was undone"


async def stored_document_outlives_authority(db: PostgresDatabase, urls: PgUrls, sep: bool) -> None:
    expires = datetime.now(UTC) + timedelta(hours=1)
    who = Identity(
        tenant_id=TENANT,
        user_id=OWNER,
        clearance=Classification.CONFIDENTIAL,
        expires_at=expires,
    )
    job = await ingest_then_crash(db, who, separate=sep)

    done, _ = await recover(
        db, urls, job, separate=sep, clock=lambda: expires + timedelta(seconds=1)
    )

    if not snapshot(urls.admin)["documents"]:
        pytest.fail("the document should be stored")
    assert done.status is JobStatus.COMPLETED, "DEFECT: a stored document is reported failed"


async def stored_document_outlives_recoveries(
    db: PostgresDatabase, urls: PgUrls, sep: bool
) -> None:
    job = await ingest_then_crash(db, separate=sep)
    with psycopg.connect(urls.admin, autocommit=True) as conn:
        conn.execute("UPDATE rag.ingest_uploads SET recovery_count = 10")

    done, claimed = await recover(db, urls, job, separate=sep)

    assert claimed == 0
    if not snapshot(urls.admin)["documents"]:
        pytest.fail("the document should be stored")
    assert done.status is JobStatus.COMPLETED, "DEFECT: a stored document is reported failed"


async def slow_first_worker_writes_nothing(db: PostgresDatabase, urls: PgUrls, sep: bool) -> None:
    """The first worker's lease lapses while it is still alive; a second one completes the job."""
    gate = Gate()
    writes = SeparateCompletion(db) if sep else PostgresVectorRepository(db)
    first = service(db, vectors=PausedBeforeWrite(writes, gate))
    job = await submit(first, ALICE, V1)
    await asyncio.wait_for(gate.reached.wait(), WAIT_S)
    done, claimed = await recover(db, urls, job, separate=sep)
    assert (claimed, done.status) == (1, JobStatus.COMPLETED)
    documents = DocumentService(vectors=PostgresVectorRepository(db), policy=default_engine())
    await documents.delete(ALICE, DOC)

    gate.release.set()
    await asyncio.wait_for(first.wait_idle(), WAIT_S)

    assert snapshot(urls.admin)["documents"] == [], "DEFECT: the deleted document is back"
    assert await PostgresJobRepository(db).get(TENANT, job.job_id) == done


Scenario = Callable[[PostgresDatabase, PgUrls, bool], Awaitable[None]]
SCENARIOS: list[Scenario] = [
    deleted_document_stays_deleted,
    newer_upload_is_kept,
    reclassification_is_kept,
    stored_document_outlives_authority,
    stored_document_outlives_recoveries,
    slow_first_worker_writes_nothing,
]


@pytest.mark.parametrize("scenario", SCENARIOS)
async def test_recovery_after_a_commit_changes_nothing(
    pg_clean: PgUrls, pg_db: PostgresDatabase, scenario: Scenario
) -> None:
    await scenario(pg_db, pg_clean, False)


@pytest.mark.parametrize("scenario", SCENARIOS)
async def test_mutant_completing_the_job_separately_brings_the_defect_back(
    pg_clean: PgUrls, pg_db: PostgresDatabase, scenario: Scenario
) -> None:
    with pytest.raises(AssertionError, match="DEFECT"):
        await scenario(pg_db, pg_clean, True)
