"""PostgresVectorRepository: exact (no ANN index) tenant-scoped vector search.

Every statement runs inside db.tenant_tx(tenant_id) (RLS + an explicit tenant predicate). Every
read on behalf of a caller (search, counts, parents, visible documents) is built in visible.py from
the caller's visibility scope and filters BEFORE ranking, so a selective filter can never
under-return; this module keeps the writes and the unscoped-by-design reads. Writes to one
document serialise on a transaction-level advisory lock taken before the existing row is read,
which makes the guard callback atomic with the write (a FOR UPDATE cannot lock a row that does
not exist yet)."""

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from pgvector import Vector
from psycopg.types.json import Jsonb

from rag_harness_service.authz.scope import VisibilityScope
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import (
    ChunkRecord,
    DocumentInfo,
    LexicalTerm,
    ParentBlock,
    SearchHit,
)
from rag_harness_service.repositories.base import (
    Bm25Params,
    DocumentGuard,
    MutationGuard,
    VectorRepository,
)
from rag_harness_service.repositories.memory import _validate_chunks
from rag_harness_service.repositories.postgres import lexical, visible
from rag_harness_service.repositories.postgres.jobs import complete_active_job

if TYPE_CHECKING:
    from rag_harness_service.repositories.postgres.database import PostgresDatabase

_LOCK_SQL = "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))"

# Unscoped by design: the write path must see a hidden existing row to guard a replace, and the
# service's own authority checks (get_document_unscoped) decide visibility themselves.
_SELECT_DOCUMENT = """
SELECT tenant_id, doc_id, owner_user_id, classification, source_name, embedding_model,
       embedding_dim, chunk_count, created_at, updated_at, analyzer_version, chunker_version,
       department, region, tags
FROM rag.documents WHERE tenant_id = %s AND doc_id = %s
"""

_COUNT_CHUNKS = "SELECT count(*) AS n FROM rag.chunks WHERE tenant_id = %s"

_UPSERT_DOCUMENT = """
INSERT INTO rag.documents (tenant_id, doc_id, owner_user_id, classification, source_name,
                           embedding_model, embedding_dim, chunk_count, created_at, updated_at,
                           analyzer_version, chunker_version, department, region, tags)
VALUES (%(tenant_id)s, %(doc_id)s, %(owner)s, %(classification)s, %(source_name)s, %(model)s,
        %(dim)s, %(chunk_count)s, %(now)s, %(now)s, %(analyzer_version)s, %(chunker_version)s,
        %(department)s, %(region)s, %(tags)s)
ON CONFLICT (tenant_id, doc_id) DO UPDATE SET
    classification = EXCLUDED.classification,
    source_name = EXCLUDED.source_name,
    embedding_model = EXCLUDED.embedding_model,
    embedding_dim = EXCLUDED.embedding_dim,
    chunk_count = EXCLUDED.chunk_count,
    updated_at = EXCLUDED.updated_at,
    analyzer_version = EXCLUDED.analyzer_version,
    chunker_version = EXCLUDED.chunker_version,
    department = EXCLUDED.department,
    region = EXCLUDED.region,
    tags = EXCLUDED.tags
"""

_INSERT_CHUNK = """
INSERT INTO rag.chunks (tenant_id, doc_id, chunk_id, text, embedding, embedding_model,
                        embedding_dim, metadata, analyzer_version, term_count, parent_id)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""

_INSERT_PARENT = """
INSERT INTO rag.chunk_parents (tenant_id, doc_id, parent_id, text) VALUES (%s, %s, %s, %s)
"""


def _lock_key(tenant_id: str, doc_id: str) -> str:
    return f"doc:{tenant_id}:{doc_id}"


class PostgresVectorRepository(VectorRepository):
    def __init__(self, db: "PostgresDatabase") -> None:
        self._db = db

    async def _locked_document(self, cur: Any, tenant_id: str, doc_id: str) -> DocumentInfo | None:
        """Take the per-document write lock, THEN read the row it protects."""
        await cur.execute(_LOCK_SQL, (_lock_key(tenant_id, doc_id),))
        await cur.execute(_SELECT_DOCUMENT, (tenant_id, doc_id))
        row = await cur.fetchone()
        return None if row is None else visible.document_info(row)

    async def upsert_document(
        self,
        tenant_id: str,
        doc_id: str,
        chunks: Sequence[ChunkRecord],
        *,
        owner_user_id: str,
        source_name: str,
        guard: DocumentGuard | None = None,
        parents: Sequence[ParentBlock] = (),
        chunker_version: str | None = None,
        job_id: str | None = None,
    ) -> int:
        _validate_chunks(tenant_id, doc_id, chunks, parents, chunker_version)
        first = chunks[0]
        dim = len(first.embedding)
        rows = [
            (
                tenant_id,
                doc_id,
                chunk.chunk_id,
                chunk.text,
                Vector(list(chunk.embedding)),
                chunk.embedding_model,
                dim,
                Jsonb(dict(chunk.metadata)),
                chunk.analyzer_version,
                chunk.term_count,
                chunk.parent_id,
            )
            for chunk in chunks
        ]
        parent_rows = [(tenant_id, doc_id, p.parent_id, p.text) for p in parents]
        async with self._db.tenant_tx(tenant_id) as cur:
            existing = await self._locked_document(cur, tenant_id, doc_id)
            if guard is not None:
                guard(existing)  # whatever it raises rolls the transaction back
            await cur.execute(
                _UPSERT_DOCUMENT,
                {
                    "tenant_id": tenant_id,
                    "doc_id": doc_id,
                    "owner": owner_user_id,  # ignored by DO UPDATE: a replacement keeps owner
                    "classification": first.classification.value,
                    "source_name": source_name,
                    "model": first.embedding_model,
                    "dim": dim,
                    "chunk_count": len(chunks),
                    "now": datetime.now(UTC),  # created_at is likewise only set on insert
                    "analyzer_version": first.analyzer_version,
                    "chunker_version": chunker_version,
                    "department": first.department,
                    "region": first.region,
                    "tags": sorted(first.tags),
                },
            )
            # Order matters: chunks first (cascades to their postings), then the parents they
            # referenced (the parent foreign key cascades to chunks, which are already gone),
            # then parents before the chunks that name them.
            await cur.execute(
                "DELETE FROM rag.chunks WHERE tenant_id = %s AND doc_id = %s", (tenant_id, doc_id)
            )
            await cur.execute(
                "DELETE FROM rag.chunk_parents WHERE tenant_id = %s AND doc_id = %s",
                (tenant_id, doc_id),
            )
            if parent_rows:
                await cur.executemany(_INSERT_PARENT, parent_rows)
            await cur.executemany(_INSERT_CHUNK, rows)
            await lexical.insert_index_rows(cur, tenant_id, doc_id, chunks)
            if job_id is not None:
                # Last: the job row is locked (heartbeats wait on it) only until the commit.
                await complete_active_job(cur, tenant_id, job_id, len(chunks))
        return len(chunks)

    async def get_document_unscoped(self, tenant_id: str, doc_id: str) -> DocumentInfo | None:
        async with self._db.tenant_tx(tenant_id) as cur:
            await cur.execute(_SELECT_DOCUMENT, (tenant_id, doc_id))
            row = await cur.fetchone()
        return None if row is None else visible.document_info(row)

    async def get_visible_document(
        self, tenant_id: str, doc_id: str, *, scope: VisibilityScope
    ) -> DocumentInfo | None:
        async with self._db.tenant_tx(tenant_id) as cur:
            return await visible.get_visible_document(cur, tenant_id, doc_id, scope=scope)

    async def visible_doc_ids(
        self, tenant_id: str, doc_ids: Sequence[str], *, scope: VisibilityScope
    ) -> frozenset[str]:
        async with self._db.tenant_tx(tenant_id) as cur:
            return await visible.visible_doc_ids(cur, tenant_id, doc_ids, scope=scope)

    async def delete_document(
        self, tenant_id: str, doc_id: str, *, guard: MutationGuard | None = None
    ) -> int:
        async with self._db.tenant_tx(tenant_id) as cur:
            existing = await self._locked_document(cur, tenant_id, doc_id)
            if existing is None:
                return 0
            if guard is not None:
                guard(existing)
            await cur.execute(
                "DELETE FROM rag.documents WHERE tenant_id = %s AND doc_id = %s",
                (tenant_id, doc_id),
            )  # chunks cascade
            return existing.chunk_count

    async def reclassify_document(
        self,
        tenant_id: str,
        doc_id: str,
        classification: Classification,
        *,
        guard: MutationGuard | None = None,
    ) -> DocumentInfo | None:
        async with self._db.tenant_tx(tenant_id) as cur:
            existing = await self._locked_document(cur, tenant_id, doc_id)
            if existing is None:
                return None
            if guard is not None:
                guard(existing)
            await cur.execute(
                "UPDATE rag.documents SET classification = %s, updated_at = %s "
                "WHERE tenant_id = %s AND doc_id = %s "
                "RETURNING tenant_id, doc_id, owner_user_id, classification, source_name, "
                "embedding_model, embedding_dim, chunk_count, created_at, updated_at, "
                "analyzer_version, chunker_version, department, region, tags",
                (Classification(classification).value, datetime.now(UTC), tenant_id, doc_id),
            )
            row = await cur.fetchone()
        return None if row is None else visible.document_info(row)

    async def search(
        self,
        tenant_id: str,
        query_embedding: Sequence[float],
        *,
        embedding_model: str,
        scope: VisibilityScope,
        top_k: int,
    ) -> list[SearchHit]:
        # An empty or oversized query can match no stored row (dimension 1..16000) and cannot be
        # sent as a pgvector value.
        if top_k <= 0 or visible.dense_params(query_embedding) is None:
            return []
        async with self._db.tenant_tx(tenant_id) as cur:
            return await visible.search_dense(
                cur,
                tenant_id,
                query_embedding,
                embedding_model=embedding_model,
                scope=scope,
                top_k=top_k,
            )

    async def count_stale_embeddings(
        self,
        tenant_id: str,
        *,
        embedding_model: str,
        embedding_dim: int,
        scope: VisibilityScope,
    ) -> int:
        async with self._db.tenant_tx(tenant_id) as cur:
            return await visible.count_stale_embeddings(
                cur,
                tenant_id,
                embedding_model=embedding_model,
                embedding_dim=embedding_dim,
                scope=scope,
            )

    async def search_lexical(
        self,
        tenant_id: str,
        terms: Sequence[LexicalTerm],
        *,
        analyzer_version: str,
        embedding_model: str,
        query_embedding: Sequence[float],
        scope: VisibilityScope,
        top_k: int,
        params: Bm25Params,
    ) -> list[SearchHit]:
        async with self._db.tenant_tx(tenant_id) as cur:
            return await visible.search_lexical(
                cur,
                tenant_id,
                terms,
                analyzer_version=analyzer_version,
                embedding_model=embedding_model,
                query_embedding=query_embedding,
                scope=scope,
                top_k=top_k,
                params=params,
            )

    async def search_identifiers(
        self,
        tenant_id: str,
        values: Sequence[str],
        *,
        analyzer_version: str,
        embedding_model: str,
        query_embedding: Sequence[float],
        scope: VisibilityScope,
        top_k: int,
    ) -> list[SearchHit]:
        async with self._db.tenant_tx(tenant_id) as cur:
            return await visible.search_identifiers(
                cur,
                tenant_id,
                values,
                analyzer_version=analyzer_version,
                embedding_model=embedding_model,
                query_embedding=query_embedding,
                scope=scope,
                top_k=top_k,
            )

    async def get_parent_blocks(
        self,
        tenant_id: str,
        keys: Sequence[tuple[str, str]],
        *,
        scope: VisibilityScope,
    ) -> dict[tuple[str, str], str]:
        async with self._db.tenant_tx(tenant_id) as cur:
            return await visible.get_parent_blocks(cur, tenant_id, keys, scope=scope)

    async def count_stale_analyzer(
        self,
        tenant_id: str,
        *,
        analyzer_version: str,
        embedding_model: str,
        embedding_dim: int,
        scope: VisibilityScope,
    ) -> int:
        async with self._db.tenant_tx(tenant_id) as cur:
            return await visible.count_stale_analyzer(
                cur,
                tenant_id,
                analyzer_version=analyzer_version,
                embedding_model=embedding_model,
                embedding_dim=embedding_dim,
                scope=scope,
            )

    async def list_document_ids(
        self, tenant_id: str, *, after: str | None = None, limit: int = 1000
    ) -> list[str]:
        async with self._db.tenant_tx(tenant_id) as cur:
            return await lexical.list_document_ids(cur, tenant_id, after=after, limit=limit)

    async def count(self, tenant_id: str) -> int:
        async with self._db.tenant_tx(tenant_id) as cur:
            await cur.execute(_COUNT_CHUNKS, (tenant_id,))
            row = await cur.fetchone()
        return int(row["n"])
