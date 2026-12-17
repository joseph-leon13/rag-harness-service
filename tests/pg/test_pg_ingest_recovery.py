"""Durable-upload resume against Postgres (no HTTP layer): resume and recovery exhaustion."""

import hashlib
from datetime import UTC, datetime

import psycopg
import pytest

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import IngestJob, JobStatus, StoredUpload
from rag_harness_service.repositories.postgres.database import PostgresDatabase
from rag_harness_service.repositories.postgres.jobs import PostgresJobRepository
from rag_harness_service.repositories.postgres.uploads import PostgresBlobStore
from rag_harness_service.repositories.postgres.vector import PostgresVectorRepository
from rag_harness_service.services.ingestion import IngestionService
from rag_harness_service.services.job_maintenance import JobMaintenance
from tests.authzhelpers import default_engine
from tests.data.test_data_ingestion_service import FakeBreakers
from tests.fakes import FakeModelProvider, HashingEmbeddings, make_settings
from tests.pgtest import PgUrls

pytestmark = pytest.mark.postgres

T0 = datetime(2026, 1, 1, tzinfo=UTC)
TEXT = (b"The quick brown fox jumps over the lazy dog. " * 40) + b"Needle sentence about llamas."


def make_job(
    job_id: str, tenant: str = "tenant-a", status: JobStatus = JobStatus.QUEUED
) -> IngestJob:
    return IngestJob(
        job_id=job_id,
        tenant_id=tenant,
        user_id="alice",
        doc_id="d",
        source_name="a.txt",
        classification=Classification.INTERNAL,
        status=status,
        created_at=T0,
        updated_at=T0,
    )


def make_upload(job_id: str, tenant: str = "tenant-a", content: bytes = TEXT) -> StoredUpload:
    return StoredUpload(
        tenant_id=tenant,
        job_id=job_id,
        content=content,
        content_type="text/plain",
        content_sha256=hashlib.sha256(content).hexdigest(),
        submitter_clearance=Classification.INTERNAL,
        submitter_roles=frozenset(),
    )


def build_service(pg_db: PostgresDatabase) -> IngestionService:
    settings = make_settings(chunk_size=200, chunk_overlap=20)
    return IngestionService(
        policy=default_engine(),
        settings=settings,
        vectors=PostgresVectorRepository(pg_db),
        jobs=PostgresJobRepository(pg_db),
        blobs=PostgresBlobStore(pg_db),
        models=FakeModelProvider(embeddings=HashingEmbeddings()),
        breakers=FakeBreakers(),
    )


def _age_lease(pg_clean: PgUrls, tenant: str, job_ids: tuple[str, ...]) -> None:
    with psycopg.connect(pg_clean.admin, autocommit=True) as conn:
        conn.execute(
            "UPDATE rag.ingest_jobs SET lease_at = now() - interval '1 hour' "
            "WHERE tenant_id = %s AND job_id = ANY(%s)",
            (tenant, list(job_ids)),
        )


async def test_resume_of_a_stale_job_completes_it_and_deletes_the_upload(
    pg_clean: PgUrls, pg_db: PostgresDatabase
) -> None:
    jobs = PostgresJobRepository(pg_db)
    blobs = PostgresBlobStore(pg_db)
    service = build_service(pg_db)

    await jobs.create(make_job("j1", status=JobStatus.RUNNING))
    await blobs.put(make_upload("j1"))
    _age_lease(pg_clean, "tenant-a", ("j1",))

    keys = await jobs.claim_stale(lease_seconds=300, max_recoveries=2, limit=10)
    assert keys == [("tenant-a", "j1")]

    assert await service.resume(keys) == 1
    await service.wait_idle()

    done = await jobs.get("tenant-a", "j1")
    assert done.status is JobStatus.COMPLETED
    assert await blobs.get("tenant-a", "j1") is None


async def test_recovery_exhaustion_fails_the_job_and_deletes_the_bytes(
    pg_clean: PgUrls, pg_db: PostgresDatabase
) -> None:
    jobs = PostgresJobRepository(pg_db)
    blobs = PostgresBlobStore(pg_db)
    vectors = PostgresVectorRepository(pg_db)

    await jobs.create(make_job("j1", status=JobStatus.RUNNING))
    await blobs.put(make_upload("j1"))
    _age_lease(pg_clean, "tenant-a", ("j1",))

    # max_recoveries=1: the first claim exhausts the budget, so a second pass claims nothing and
    # the sweep fails the still-stale job, deleting its bytes.
    first = await jobs.claim_stale(lease_seconds=300, max_recoveries=1, limit=10)
    assert first == [("tenant-a", "j1")]
    # Simulate the resumed job being interrupted again: leave it running and stale.
    await jobs.update("tenant-a", "j1", status=JobStatus.RUNNING)
    _age_lease(pg_clean, "tenant-a", ("j1",))

    # Recovery count is now 1 == max: the second claim returns nothing.
    assert await jobs.claim_stale(lease_seconds=300, max_recoveries=1, limit=10) == []

    failed = await jobs.fail_stale(lease_seconds=300)
    assert failed == 1
    job = await jobs.get("tenant-a", "j1")
    assert job.status is JobStatus.FAILED
    assert await blobs.get("tenant-a", "j1") is None
    assert await vectors.count("tenant-a") == 0


async def test_a_job_with_no_upload_is_failed_as_interrupted_not_resumed(
    pg_clean: PgUrls, pg_db: PostgresDatabase
) -> None:
    jobs = PostgresJobRepository(pg_db)
    service = build_service(pg_db)

    await jobs.create(make_job("j1", status=JobStatus.RUNNING))
    _age_lease(pg_clean, "tenant-a", ("j1",))

    # No upload: claim_stale has nothing to return; the sweep fails it as interrupted.
    assert await jobs.claim_stale(lease_seconds=300, max_recoveries=2, limit=10) == []
    assert await jobs.fail_stale(lease_seconds=300) == 1
    job = await jobs.get("tenant-a", "j1")
    assert job.status is JobStatus.FAILED
    assert job.error and "INGEST_INTERRUPTED" in job.error
    # resume of the (now terminal) job is a no-op even with a direct key
    assert await service.resume([("tenant-a", "j1")]) == 0


async def test_job_maintenance_against_postgres_resumes_and_completes(
    pg_clean: PgUrls, pg_db: PostgresDatabase
) -> None:
    jobs = PostgresJobRepository(pg_db)
    blobs = PostgresBlobStore(pg_db)
    vectors = PostgresVectorRepository(pg_db)
    service = build_service(pg_db)

    await jobs.create(make_job("j1", status=JobStatus.RUNNING))
    await blobs.put(make_upload("j1"))
    _age_lease(pg_clean, "tenant-a", ("j1",))

    maintenance = JobMaintenance(
        jobs=jobs,
        active_jobs=lambda: [],
        resume=service.resume,
        lease_seconds=300.0,
        heartbeat_seconds=3600.0,
        max_recoveries=2,
        recovery_batch=10,
    )

    assert await maintenance.run_once() == (0, 1, 0)
    await service.wait_idle()

    done = await jobs.get("tenant-a", "j1")
    assert done.status is JobStatus.COMPLETED
    assert await blobs.get("tenant-a", "j1") is None
    assert await vectors.count("tenant-a") > 0


async def test_job_maintenance_recovery_batch_one_fails_nothing_on_the_first_pass(
    pg_clean: PgUrls, pg_db: PostgresDatabase
) -> None:
    jobs = PostgresJobRepository(pg_db)
    blobs = PostgresBlobStore(pg_db)
    service = build_service(pg_db)

    for jid in ("j1", "j2", "j3"):
        await jobs.create(make_job(jid, status=JobStatus.RUNNING))
        await blobs.put(make_upload(jid))
    _age_lease(pg_clean, "tenant-a", ("j1", "j2", "j3"))

    maintenance = JobMaintenance(
        jobs=jobs,
        active_jobs=lambda: [],
        resume=service.resume,
        lease_seconds=300.0,
        heartbeat_seconds=3600.0,
        max_recoveries=2,
        recovery_batch=1,
    )

    assert await maintenance.run_once() == (0, 1, 0)
    await service.wait_idle()

    statuses = [await jobs.get("tenant-a", jid) for jid in ("j1", "j2", "j3")]
    assert all(job.status is not JobStatus.FAILED for job in statuses)
