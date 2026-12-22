"""The Postgres lexical SQL itself: row-level security on the postings under a tenant transaction,
the cascade of a document's postings, the writer's COPY-free rule, and the dense guard shared with
the vector search."""

import dataclasses
import inspect
import math

import psycopg
import pytest

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.repositories.base import Bm25Params
from rag_harness_service.repositories.postgres import lexical, visible
from rag_harness_service.repositories.postgres.vector import PostgresVectorRepository
from tests.authzhelpers import scope_allowing
from tests.lexicalhelpers import MODEL, QUERY, analyzer, indexed_chunk, terms_of_text
from tests.pgtest import PgUrls

pytestmark = pytest.mark.postgres

ALL = frozenset(Classification)
TABLES = ("chunk_terms", "chunk_identifiers", "chunk_parents")


async def put(repo, tenant, doc, chunks):
    await repo.upsert_document(tenant, doc, chunks, owner_user_id="o", source_name=f"{doc}.txt")


def admin_count(urls: PgUrls, table: str, tenant: str | None = None) -> int:
    with psycopg.connect(urls.admin, autocommit=True) as conn:
        if tenant is None:
            return conn.execute(f"SELECT count(*) FROM rag.{table}").fetchone()[0]
        return conn.execute(
            f"SELECT count(*) FROM rag.{table} WHERE tenant_id = %s", (tenant,)
        ).fetchone()[0]


async def test_a_raw_postings_select_under_a_tenant_transaction_sees_only_that_tenant(
    pg_db, pg_clean
):
    repo = PostgresVectorRepository(pg_db)
    await put(repo, "A", "doc", [indexed_chunk("A", "doc", 0, "alpha beta E1042")])
    await put(repo, "B", "doc", [indexed_chunk("B", "doc", 0, "alpha gamma delta ERR-4031")])
    total = admin_count(pg_clean, "chunk_terms")
    assert total > admin_count(pg_clean, "chunk_terms", "A") > 0

    async with pg_db.tenant_tx("A") as cur:
        await cur.execute(
            "SELECT count(*) AS n, count(DISTINCT tenant_id) AS tenants FROM rag.chunk_terms"
        )
        row = await cur.fetchone()
        await cur.execute("SELECT count(*) AS n FROM rag.chunk_identifiers")
        identifier_row = await cur.fetchone()

    assert row["n"] == admin_count(pg_clean, "chunk_terms", "A") and row["tenants"] == 1
    assert identifier_row["n"] == admin_count(pg_clean, "chunk_identifiers", "A")


async def test_the_writer_stores_every_term_and_identifier_of_every_chunk(pg_db, pg_clean):
    repo = PostgresVectorRepository(pg_db)
    chunks = [
        indexed_chunk("A", "doc", 0, "alpha alpha beta E1042 E1042"),
        indexed_chunk("A", "doc", 1, "gamma"),
        indexed_chunk("A", "doc", 2, "the and of"),
    ]

    await put(repo, "A", "doc", chunks)

    assert admin_count(pg_clean, "chunk_terms") == sum(len(c.terms) for c in chunks)
    assert admin_count(pg_clean, "chunk_identifiers") == sum(len(c.identifiers) for c in chunks)
    with psycopg.connect(pg_clean.admin, autocommit=True) as conn:
        tf = conn.execute("SELECT tf FROM rag.chunk_terms WHERE term = 'alpha'").fetchone()[0]
        count = conn.execute(
            "SELECT count FROM rag.chunk_identifiers WHERE value = 'E1042'"
        ).fetchone()[0]
    assert (tf, count) == (2, 2)


async def test_replacing_and_deleting_a_document_cascade_every_posting_table(pg_db, pg_clean):
    from rag_harness_service.models.domain import ParentBlock

    repo = PostgresVectorRepository(pg_db)
    chunk = dataclasses.replace(indexed_chunk("A", "doc", 0, "alpha E1042"), parent_id="p1")
    await repo.upsert_document(
        "A", "doc", [chunk], owner_user_id="o", source_name="d", parents=[ParentBlock("p1", "t")]
    )
    assert all(admin_count(pg_clean, table) > 0 for table in TABLES)

    await put(repo, "A", "doc", [indexed_chunk("A", "doc", 0, "beta")])
    assert admin_count(pg_clean, "chunk_terms") == 1
    assert admin_count(pg_clean, "chunk_identifiers") == 0
    assert admin_count(pg_clean, "chunk_parents") == 0

    await repo.delete_document("A", "doc")
    assert all(admin_count(pg_clean, table) == 0 for table in TABLES)


def test_the_postings_writer_never_uses_copy():
    """COPY ... FROM STDIN is not subject to the row-level security policy: postings go through
    executemany like every other tenant write."""
    source = inspect.getsource(lexical)

    assert "executemany" in source
    assert ".copy(" not in source


async def test_the_dense_score_of_a_lexical_hit_is_the_vector_search_score(pg_db):
    repo = PostgresVectorRepository(pg_db)
    await put(repo, "A", "d1", [indexed_chunk("A", "d1", 0, "alpha", embedding=(1.0, 2.0, 3.0))])
    await put(repo, "A", "d2", [indexed_chunk("A", "d2", 0, "alpha", embedding=(0.0, 0.0, 0.0))])
    dense = {
        hit.chunk.chunk_id: hit.score
        for hit in await repo.search(
            "A", QUERY, embedding_model=MODEL, scope=scope_allowing("A", ALL), top_k=10
        )
    }

    hits = await repo.search_lexical(
        "A",
        terms_of_text("alpha"),
        analyzer_version=analyzer().version,
        embedding_model=MODEL,
        query_embedding=QUERY,
        scope=scope_allowing("A", ALL),
        top_k=10,
        params=Bm25Params(k1=1.2, b=0.75),
    )

    assert {h.chunk.chunk_id: h.dense_score for h in hits} == dense
    assert dense["d2#00000"] == 0.0 and all(math.isfinite(v) for v in dense.values())


class RecordingCursor:
    """Keeps the statement a search would run, and returns no rows."""

    async def execute(self, text, arguments):
        self.statement = (text, arguments)

    async def fetchall(self):
        return []


async def test_the_corpus_statistics_are_computed_once_per_query(pg_db):
    """Inlined into the scoring join, they are recomputed for every matching row: seconds per
    query on a few thousand documents, with the same results, so only the plan shows it."""
    recorder = RecordingCursor()
    await visible.search_lexical(
        recorder,
        "A",
        terms_of_text("alpha beta"),
        analyzer_version=analyzer().version,
        embedding_model=MODEL,
        query_embedding=QUERY,
        scope=scope_allowing("A", ALL),
        top_k=10,
        params=Bm25Params(k1=1.2, b=0.75),
    )
    text, arguments = recorder.statement

    async with pg_db.tenant_tx("A") as cur:
        await cur.execute("EXPLAIN " + text, arguments)
        plan = [row["QUERY PLAN"].strip() for row in await cur.fetchall()]

    assert "CTE stats" in plan
    assert "CTE df" in plan
