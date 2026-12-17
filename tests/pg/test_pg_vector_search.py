"""Postgres-only vector behavior: selective-filter recall, RLS visibility, collation order."""

import pytest

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import ChunkRecord
from rag_harness_service.repositories.postgres.vector import PostgresVectorRepository
from tests.authzhelpers import scope_allowing

pytestmark = pytest.mark.postgres

MODEL = "m1"
ALL = frozenset(Classification)


def chunk(
    tenant: str,
    doc: str,
    chunk_id: str,
    embedding: tuple[float, ...],
    classification: Classification = Classification.PUBLIC,
) -> ChunkRecord:
    return ChunkRecord(
        tenant_id=tenant,
        doc_id=doc,
        chunk_id=chunk_id,
        text=chunk_id,
        embedding=embedding,
        classification=classification,
        embedding_model=MODEL,
    )


async def put(repo, tenant, doc, chunks):
    return await repo.upsert_document(
        tenant, doc, chunks, owner_user_id="owner", source_name=f"{doc}.txt"
    )


async def search(repo, tenant, query=(1.0, 0.0), allowed=ALL, top_k=10):
    return await repo.search(
        tenant, query, embedding_model=MODEL, scope=scope_allowing(tenant, allowed), top_k=top_k
    )


async def test_selective_tenant_filter_returns_all_of_top_k(pg_db):
    repo = PostgresVectorRepository(pg_db)
    # tenant B holds 500 chunks NEARER to the query than any of A's 3
    await put(repo, "B", "big", [chunk("B", "big", f"b{i:04d}", (1.0, 0.0)) for i in range(500)])
    await put(repo, "A", "small", [chunk("A", "small", f"a{i}", (0.2, 1.0)) for i in range(3)])

    hits = await search(repo, "A", top_k=3)

    assert [h.chunk.chunk_id for h in hits] == ["a0", "a1", "a2"]
    assert {h.chunk.tenant_id for h in hits} == {"A"}


async def test_selective_classification_filter_returns_all_of_top_k(pg_db):
    repo = PostgresVectorRepository(pg_db)
    secret = Classification.RESTRICTED
    await put(
        repo,
        "A",
        "secret",
        [chunk("A", "secret", f"s{i:04d}", (1.0, 0.0), secret) for i in range(500)],
    )
    await put(
        repo,
        "A",
        "open",
        [chunk("A", "open", f"o{i}", (0.2, 1.0), Classification.INTERNAL) for i in range(3)],
    )

    hits = await search(
        repo, "A", allowed=frozenset({Classification.PUBLIC, Classification.INTERNAL}), top_k=3
    )

    assert [h.chunk.chunk_id for h in hits] == ["o0", "o1", "o2"]


async def test_raw_unfiltered_count_inside_tenant_tx_sees_only_that_tenant(pg_db):
    repo = PostgresVectorRepository(pg_db)
    await put(repo, "A", "d", [chunk("A", "d", f"a{i}", (1.0, 0.0)) for i in range(3)])
    await put(repo, "B", "d", [chunk("B", "d", f"b{i}", (1.0, 0.0)) for i in range(5)])

    async with pg_db.tenant_tx("A") as cur:
        await cur.execute("SELECT count(*) AS n FROM rag.chunks")
        chunks_seen = (await cur.fetchone())["n"]
        await cur.execute("SELECT count(*) AS n FROM rag.documents")
        docs_seen = (await cur.fetchone())["n"]

    assert (chunks_seen, docs_seen) == (3, 1)


async def test_outside_tenant_tx_no_chunk_is_visible(pg_db):
    repo = PostgresVectorRepository(pg_db)
    await put(repo, "A", "d", [chunk("A", "d", "a0", (1.0, 0.0))])

    async with pg_db.global_tx() as cur:
        await cur.execute("SELECT count(*) AS n FROM rag.chunks")
        assert (await cur.fetchone())["n"] == 0


async def test_chunk_ids_sort_in_python_codepoint_order(pg_db):
    repo = PostgresVectorRepository(pg_db)
    ids = ["a-1", "a_1", "A-1", "a1", "B", "a", "Z", "b"]
    await put(repo, "A", "d", [chunk("A", "d", cid, (1.0, 0.0)) for cid in ids])

    hits = await search(repo, "A", top_k=20)

    assert [h.chunk.chunk_id for h in hits] == sorted(ids)


async def test_embedding_dimension_check_is_enforced_by_the_schema(pg_db):
    import psycopg

    repo = PostgresVectorRepository(pg_db)
    await put(repo, "A", "d", [chunk("A", "d", "c0", (1.0, 0.0))])

    with pytest.raises(psycopg.errors.CheckViolation):
        async with pg_db.tenant_tx("A") as cur:
            await cur.execute("UPDATE rag.chunks SET embedding_dim = 3 WHERE tenant_id = 'A'")


async def test_invalid_tenant_id_is_refused_before_any_sql(pg_db):
    repo = PostgresVectorRepository(pg_db)
    with pytest.raises(ValueError):
        await search(repo, "bad:tenant")
    with pytest.raises(ValueError):
        await repo.count("")
