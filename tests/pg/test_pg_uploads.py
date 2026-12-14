"""PostgresBlobStore and claim_stale against the migrated test database (-m postgres)."""

import hashlib
from datetime import UTC, datetime

import psycopg
import pytest
from psycopg import errors

from rag_harness_service.core.exceptions import JobNotFoundError
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import IngestJob, JobStatus, StoredUpload
from rag_harness_service.repositories.postgres.database import PostgresDatabase
from rag_harness_service.repositories.postgres.jobs import PostgresJobRepository
from rag_harness_service.repositories.postgres.uploads import PostgresBlobStore
from tests.pgtest import PgUrls

pytestmark = pytest.mark.postgres

T0 = datetime(2026, 1, 1, tzinfo=UTC)


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def make_job(job_id: str, tenant: str = "t1") -> IngestJob:
    return IngestJob(
        job_id=job_id,
        tenant_id=tenant,
        user_id="u",
        doc_id="d",
        source_name="a.txt",
        classification=Classification.PUBLIC,
        status=JobStatus.RUNNING,
        created_at=T0,
        updated_at=T0,
    )


def make_upload(job_id: str, tenant: str = "t1", content: bytes = b"bytes") -> StoredUpload:
    return StoredUpload(
        tenant_id=tenant,
        job_id=job_id,
        content=content,
        content_type="text/plain",
        content_sha256=sha256(content),
        submitter_clearance=Classification.INTERNAL,
        submitter_roles=frozenset({"writer"}),
    )


async def _seed_job_and_upload(pg_db: PostgresDatabase, job_id: str, *, tenant: str = "t1") -> None:
    jobs = PostgresJobRepository(pg_db)
    blobs = PostgresBlobStore(pg_db)
    await jobs.create(make_job(job_id, tenant))
    await blobs.put(make_upload(job_id, tenant))


def _age_lease(pg_clean: PgUrls, tenant: str, job_ids: tuple[str, ...]) -> None:
    with psycopg.connect(pg_clean.admin, autocommit=True) as conn:
        conn.execute(
            "UPDATE rag.ingest_jobs SET lease_at = now() - interval '1 hour' "
            "WHERE tenant_id = %s AND job_id = ANY(%s)",
            (tenant, list(job_ids)),
        )


# --- round trip and RLS isolation ---


async def test_put_get_delete_round_trip(pg_db: PostgresDatabase) -> None:
    blobs = PostgresBlobStore(pg_db)
    jobs = PostgresJobRepository(pg_db)
    await jobs.create(make_job("j1"))
    await blobs.put(make_upload("j1"))

    stored = await blobs.get("t1", "j1")

    assert stored is not None and stored.content == b"bytes"
    assert stored.submitter_roles == frozenset({"writer"})
    assert await blobs.delete("t1", "j1") is True
    assert await blobs.get("t1", "j1") is None
    assert await blobs.delete("t1", "j1") is False


async def test_put_twice_is_a_value_error(pg_db: PostgresDatabase) -> None:
    blobs = PostgresBlobStore(pg_db)
    jobs = PostgresJobRepository(pg_db)
    await jobs.create(make_job("j1"))
    await blobs.put(make_upload("j1"))

    with pytest.raises(ValueError):
        await blobs.put(make_upload("j1"))


async def test_put_without_a_job_is_a_not_found_error(pg_db: PostgresDatabase) -> None:
    blobs = PostgresBlobStore(pg_db)

    with pytest.raises(JobNotFoundError):
        await blobs.put(make_upload("missing"))


async def test_tenant_b_cannot_see_update_or_delete_tenant_as_upload(
    pg_db: PostgresDatabase,
) -> None:
    await _seed_job_and_upload(pg_db, "shared", tenant="t1")
    blobs = PostgresBlobStore(pg_db)

    assert await blobs.get("t2", "shared") is None
    assert await blobs.delete("t2", "shared") is False


async def test_with_check_refuses_a_cross_tenant_insert(pg_db: PostgresDatabase) -> None:
    # Inside tenant scope "t1", insert a row whose tenant_id is "t2": RLS WITH CHECK refuses it.
    with pytest.raises(errors.InsufficientPrivilege):
        async with pg_db.tenant_tx("t1") as cur:
            await cur.execute(
                "INSERT INTO rag.ingest_uploads (tenant_id, job_id, content, content_sha256, "
                "submitter_clearance, submitter_roles) "
                "VALUES ('t2', 'j1', %s, %s, 'internal', ARRAY['writer'])",
                (b"bytes", sha256(b"bytes")),
            )


async def test_deleting_the_job_cascades_the_upload(
    pg_clean: PgUrls, pg_db: PostgresDatabase
) -> None:
    await _seed_job_and_upload(pg_db, "j1")
    with psycopg.connect(pg_clean.admin, autocommit=True) as conn:
        conn.execute("DELETE FROM rag.ingest_jobs WHERE tenant_id = 't1' AND job_id = 'j1'")

    assert await PostgresBlobStore(pg_db).get("t1", "j1") is None


# --- claim_stale ---


async def test_claim_returns_only_the_two_key_columns(
    pg_clean: PgUrls, pg_db: PostgresDatabase
) -> None:
    await _seed_job_and_upload(pg_db, "j1")
    _age_lease(pg_clean, "t1", ("j1",))

    async with pg_db.global_tx() as cur:
        await cur.execute("SELECT * FROM rag.claim_stale_ingest_jobs(300, 2, 10)")
        columns = [d.name for d in cur.description]
        rows = await cur.fetchall()

    assert columns == ["tenant_id", "job_id"]  # no content column crosses the function
    assert rows == [{"tenant_id": "t1", "job_id": "j1"}]


def test_claim_function_is_definer_pinned_and_granted_to_the_runtime_role_only(
    pg_migrated: PgUrls,
) -> None:
    with psycopg.connect(pg_migrated.admin) as conn:
        rows = conn.execute(
            "SELECT p.prosecdef, p.proconfig, p.proowner::regrole::text, "
            "       has_function_privilege('rag_runtime', p.oid, 'EXECUTE'), "
            "       has_function_privilege('public', p.oid, 'EXECUTE'), "
            "       pg_get_function_identity_arguments(p.oid), p.prosrc "
            "FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace "
            "WHERE n.nspname = 'rag' AND p.proname = 'claim_stale_ingest_jobs'",
        ).fetchall()
    assert len(rows) == 1, "exactly one claim_stale_ingest_jobs overload may exist"
    secdef, config, owner, runtime_can, public_can, arguments, source = rows[0]
    assert secdef and runtime_can and not public_can
    assert config == ["search_path=pg_catalog, pg_temp"]
    assert owner != "rag_app"
    assert arguments == (
        "p_lease_seconds double precision, p_max_recoveries integer, p_limit integer"
    )
    assert "least(greatest(coalesce(p_max_recoveries, 1), 1), 10)" in source
    assert "least(greatest(coalesce(p_limit, 1), 1), 100)" in source


async def test_claim_skips_locked_rows(pg_clean: PgUrls, pg_db: PostgresDatabase) -> None:
    await _seed_job_and_upload(pg_db, "locked")
    await _seed_job_and_upload(pg_db, "free")
    _age_lease(pg_clean, "t1", ("locked", "free"))

    with psycopg.connect(pg_clean.admin) as holder:
        holder.execute(
            "SELECT j.tenant_id, j.job_id FROM rag.ingest_jobs j "
            "WHERE j.tenant_id = 't1' AND j.job_id = 'locked' FOR UPDATE OF j"
        )
        # "locked" is held FOR UPDATE: SKIP LOCKED must skip it and claim only "free".
        async with pg_db.global_tx() as cur:
            await cur.execute("SELECT * FROM rag.claim_stale_ingest_jobs(300, 2, 10)")
            rows = await cur.fetchall()
        holder.rollback()

    assert rows == [{"tenant_id": "t1", "job_id": "free"}]
