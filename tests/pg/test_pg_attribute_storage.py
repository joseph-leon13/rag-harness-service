"""Document attributes in Postgres: stored, read back, applied by the scope, and closed by CHECKs.

Round trips for the three tables that carry them (documents, ingest jobs, stored uploads); a
document's visibility is exactly `scope.allows` over what was stored; a replace overwrites the
attributes; and the database itself refuses a value the application would refuse, so a malformed
stored value can never make a read raise instead of hide.
"""

from datetime import UTC, datetime

import psycopg
import pytest

from rag_harness_service.authz.predicate import DocAttributes
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import ChunkRecord, IngestJob, JobStatus, StoredUpload
from rag_harness_service.repositories.postgres.jobs import PostgresJobRepository
from rag_harness_service.repositories.postgres.uploads import PostgresBlobStore
from rag_harness_service.repositories.postgres.vector import PostgresVectorRepository
from tests.authzhelpers import scope_for
from tests.pgtest import PgUrls

pytestmark = pytest.mark.postgres

T0 = datetime(2026, 1, 1, tzinfo=UTC)
HELD = frozenset({"legal-hold", "plain"})


def chunk(doc_id: str = "d", **attributes) -> ChunkRecord:
    return ChunkRecord(
        tenant_id="t1",
        doc_id=doc_id,
        chunk_id=f"{doc_id}#00000",
        text="x",
        embedding=(1.0, 0.0),
        classification=Classification.PUBLIC,
        embedding_model="m",
        **attributes,
    )


async def put(repo: PostgresVectorRepository, record: ChunkRecord) -> None:
    await repo.upsert_document(
        "t1", record.doc_id, [record], owner_user_id="o", source_name=f"{record.doc_id}.txt"
    )


async def test_a_document_round_trips_its_attributes(pg_db, pg_clean: PgUrls) -> None:
    repo = PostgresVectorRepository(pg_db)
    await put(repo, chunk(department="sales", region="emea", tags=HELD))

    info = await repo.get_document_unscoped("t1", "d")
    assert (info.department, info.region, info.tags) == ("sales", "emea", HELD)
    scope = scope_for(
        "t1", departments=frozenset({"sales"}), regions=frozenset({"emea"}), tags=HELD
    )
    hits = await repo.search("t1", (1.0, 0.0), embedding_model="m", scope=scope, top_k=5)
    assert [(h.chunk.department, h.chunk.region, h.chunk.tags) for h in hits] == [
        ("sales", "emea", HELD)
    ]


async def test_an_attribute_free_document_reads_back_as_unscoped(pg_db, pg_clean: PgUrls) -> None:
    repo = PostgresVectorRepository(pg_db)
    await put(repo, chunk())

    info = await repo.get_document_unscoped("t1", "d")

    assert (info.department, info.region, info.tags) == (None, None, frozenset())


async def test_a_replace_overwrites_the_attributes_and_reclassify_keeps_them(
    pg_db, pg_clean: PgUrls
) -> None:
    repo = PostgresVectorRepository(pg_db)
    await put(repo, chunk(department="sales", tags=HELD))

    moved = await repo.reclassify_document("t1", "d", Classification.INTERNAL)
    assert (moved.department, moved.tags) == ("sales", HELD)

    await put(repo, chunk(region="apac"))
    info = await repo.get_document_unscoped("t1", "d")
    assert (info.department, info.region, info.tags) == (None, "apac", frozenset())


@pytest.mark.parametrize(
    ("attributes", "holder", "hidden_from_stranger"),
    [
        ({"department": "sales"}, {"departments": frozenset({"sales"})}, True),
        ({"region": "emea"}, {"regions": frozenset({"emea"})}, True),
        ({"tags": frozenset({"legal-hold"})}, {"tags": frozenset({"legal-hold"})}, True),
        ({"tags": frozenset({"plain"})}, {}, False),  # a label with no gate: visible to everyone
    ],
    ids=["department", "region", "gate-tag", "label-tag"],
)
async def test_an_attribute_bearing_document_is_visible_exactly_per_scope_allows(
    pg_db, pg_clean: PgUrls, attributes, holder, hidden_from_stranger
) -> None:
    repo = PostgresVectorRepository(pg_db)
    record = chunk(**attributes)
    await put(repo, record)
    stored = DocAttributes(record.classification, record.department, record.region, record.tags)

    for claims in (holder, {}):
        scope = scope_for("t1", **claims)
        found = await repo.get_visible_document("t1", "d", scope=scope)
        assert (found is not None) is scope.allows(stored)
        assert (await repo.visible_doc_ids("t1", ["d"], scope=scope) == {"d"}) is scope.allows(
            stored
        )
        hits = await repo.search("t1", (1.0, 0.0), embedding_model="m", scope=scope, top_k=5)
        assert bool(hits) is scope.allows(stored)
    assert scope_for("t1", **holder).allows(stored)
    assert scope_for("t1").allows(stored) is not hidden_from_stranger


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


async def test_a_job_round_trips_its_attributes_and_keeps_them_through_an_update(
    pg_db, pg_clean: PgUrls
) -> None:
    jobs = PostgresJobRepository(pg_db)
    await jobs.create(make_job(department="sales", region="emea", tags=HELD))

    loaded = await jobs.get("t1", "j1")
    updated = await jobs.update("t1", "j1", status=JobStatus.RUNNING)

    for job in (loaded, updated):
        assert (job.department, job.region, job.tags) == ("sales", "emea", HELD)


async def test_an_upload_round_trips_its_attributes(pg_db, pg_clean: PgUrls) -> None:
    await PostgresJobRepository(pg_db).create(make_job(department="sales", tags=HELD))
    blobs = PostgresBlobStore(pg_db)
    upload = StoredUpload(
        tenant_id="t1",
        job_id="j1",
        content=b"x",
        content_type="text/plain",
        content_sha256="0" * 64,
        submitter_clearance=Classification.PUBLIC,
        submitter_roles=frozenset(),
        department="sales",
        region=None,
        tags=HELD,
    )
    await blobs.put(upload)

    assert await blobs.get("t1", "j1") == upload


# --- the CHECKs: the database refuses what the application would refuse -----------------------

BAD_VALUES = [
    ("department", "Sales"),  # uppercase
    ("department", ""),
    ("department", "-lead"),
    ("department", "a" * 65),
    ("department", "two words"),
    ("region", "emea\n"),
]


@pytest.mark.parametrize(("column", "value"), BAD_VALUES)
def test_the_database_refuses_a_malformed_scalar_attribute(
    pg_clean: PgUrls, column: str, value: str
) -> None:
    with psycopg.connect(pg_clean.admin) as conn, pytest.raises(psycopg.errors.CheckViolation):
        conn.execute(
            f"INSERT INTO rag.documents (tenant_id, doc_id, owner_user_id, classification, "  # noqa: S608
            f"source_name, embedding_model, embedding_dim, chunk_count, created_at, updated_at, "
            f"{column}) VALUES ('t1', 'd', 'o', 'public', 's', 'm', 2, 1, now(), now(), %s)",
            (value,),
        )


BAD_TAGS = [
    ["Legal"],
    [""],
    ["has space"],
    ["a b"],
    [None],
    ["ok", None],
    ["x" * 65],
    [f"t{n}" for n in range(33)],
    ["good\nbad"],
]


@pytest.mark.parametrize("tags", BAD_TAGS, ids=lambda tags: repr(tags)[:30])
@pytest.mark.parametrize("table", ["documents", "ingest_jobs"])
def test_the_database_refuses_malformed_tags(pg_clean: PgUrls, table: str, tags) -> None:
    if table == "documents":
        columns = (
            "tenant_id, doc_id, owner_user_id, classification, source_name, embedding_model, "
            "embedding_dim, chunk_count, created_at, updated_at"
        )
        values = "'t1', 'd', 'o', 'public', 's', 'm', 2, 1, now(), now()"
    else:
        columns = (
            "tenant_id, job_id, user_id, doc_id, source_name, classification, status, "
            "created_at, updated_at"
        )
        values = "'t1', 'j', 'u', 'd', 's', 'public', 'queued', now(), now()"
    with psycopg.connect(pg_clean.admin) as conn, pytest.raises(psycopg.errors.CheckViolation):
        conn.execute(
            f"INSERT INTO rag.{table} ({columns}, tags) VALUES ({values}, %s)",  # noqa: S608
            (tags,),
        )


def test_the_database_refuses_a_null_tags_array(pg_clean: PgUrls) -> None:
    with psycopg.connect(pg_clean.admin) as conn, pytest.raises(psycopg.errors.NotNullViolation):
        conn.execute(
            "INSERT INTO rag.documents (tenant_id, doc_id, owner_user_id, classification, "
            "source_name, embedding_model, embedding_dim, chunk_count, created_at, updated_at, "
            "tags) VALUES ('t1', 'd', 'o', 'public', 's', 'm', 2, 1, now(), now(), NULL)"
        )


def test_the_database_accepts_the_largest_well_formed_attributes(pg_clean: PgUrls) -> None:
    tags = [f"t{n:02d}" for n in range(32)]
    with psycopg.connect(pg_clean.admin) as conn:
        conn.execute(
            "INSERT INTO rag.documents (tenant_id, doc_id, owner_user_id, classification, "
            "source_name, embedding_model, embedding_dim, chunk_count, created_at, updated_at, "
            "department, region, tags) VALUES ('t1', 'd', 'o', 'public', 's', 'm', 2, 1, now(), "
            "now(), %s, %s, %s)",
            ("a" + "b" * 63, "x.y_z-1", tags),
        )
        row = conn.execute("SELECT cardinality(tags) FROM rag.documents").fetchone()
    assert row == (32,)


def test_a_legacy_row_without_attributes_is_unscoped(pg_clean: PgUrls) -> None:
    """A row written by an older build (no attribute columns in its INSERT) takes the defaults."""
    with psycopg.connect(pg_clean.admin) as conn:
        conn.execute(
            "INSERT INTO rag.documents (tenant_id, doc_id, owner_user_id, classification, "
            "source_name, embedding_model, embedding_dim, chunk_count, created_at, updated_at) "
            "VALUES ('t1', 'd', 'o', 'public', 's', 'm', 2, 1, now(), now())"
        )
        row = conn.execute("SELECT department, region, tags FROM rag.documents").fetchone()
    assert row == (None, None, [])
