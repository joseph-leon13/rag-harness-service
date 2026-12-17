"""Until the attribute columns exist, the Postgres repositories refuse attributes instead of
dropping them (a dropped attribute would leave the document visible to everyone)."""

from datetime import UTC, datetime

import psycopg
import pytest

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import ChunkRecord, IngestJob, JobStatus, StoredUpload
from rag_harness_service.repositories.postgres.jobs import PostgresJobRepository
from rag_harness_service.repositories.postgres.uploads import PostgresBlobStore
from rag_harness_service.repositories.postgres.vector import PostgresVectorRepository
from tests.pgtest import PgUrls

pytestmark = pytest.mark.postgres

ATTRIBUTES = [{"department": "sales"}, {"region": "emea"}, {"tags": frozenset({"legal-hold"})}]
T0 = datetime(2026, 1, 1, tzinfo=UTC)


def rows(urls: PgUrls, table: str) -> int:
    with psycopg.connect(urls.admin) as conn:
        return conn.execute(f"SELECT count(*) FROM rag.{table}").fetchone()[0]  # noqa: S608


@pytest.mark.parametrize("attributes", ATTRIBUTES)
async def test_a_document_with_attributes_is_refused_and_nothing_is_written(
    pg_db, pg_clean: PgUrls, attributes
) -> None:
    record = ChunkRecord(
        tenant_id="t1",
        doc_id="d",
        chunk_id="d#00000",
        text="x",
        embedding=(1.0, 0.0),
        classification=Classification.PUBLIC,
        embedding_model="m",
        **attributes,
    )
    with pytest.raises(ValueError, match="cannot store"):
        await PostgresVectorRepository(pg_db).upsert_document(
            "t1", "d", [record], owner_user_id="o", source_name="d.txt"
        )
    assert rows(pg_clean, "documents") == 0
    assert rows(pg_clean, "chunks") == 0


def make_job(**attributes) -> IngestJob:
    return IngestJob(
        job_id="j1",
        tenant_id="t1",
        user_id="u",
        doc_id="d",
        source_name="a.txt",
        classification=Classification.PUBLIC,
        status=JobStatus.QUEUED,
        created_at=T0,
        updated_at=T0,
        **attributes,
    )


@pytest.mark.parametrize("attributes", ATTRIBUTES)
async def test_a_job_with_attributes_is_refused_and_nothing_is_written(
    pg_db, pg_clean: PgUrls, attributes
) -> None:
    with pytest.raises(ValueError, match="cannot store"):
        await PostgresJobRepository(pg_db).create(make_job(**attributes))
    assert rows(pg_clean, "ingest_jobs") == 0


@pytest.mark.parametrize("attributes", ATTRIBUTES)
async def test_an_upload_with_attributes_is_refused_and_nothing_is_written(
    pg_db, pg_clean: PgUrls, attributes
) -> None:
    await PostgresJobRepository(pg_db).create(make_job())
    upload = StoredUpload(
        tenant_id="t1",
        job_id="j1",
        content=b"x",
        content_type="text/plain",
        content_sha256="0" * 64,
        submitter_clearance=Classification.PUBLIC,
        submitter_roles=frozenset(),
        **attributes,
    )
    with pytest.raises(ValueError, match="cannot store"):
        await PostgresBlobStore(pg_db).put(upload)
    assert rows(pg_clean, "ingest_uploads") == 0
