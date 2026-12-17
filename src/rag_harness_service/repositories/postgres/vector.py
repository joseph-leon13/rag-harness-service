"""PostgresVectorRepository (slice V): exact (no ANN index) tenant-scoped vector search.

Every statement runs inside db.tenant_tx(tenant_id) (RLS + an explicit tenant predicate). Search
filters by tenant, document classification and (embedding_model, dimension) BEFORE ranking, so a
selective filter can never under-return. Writes to one document serialise on a transaction-level
advisory lock taken before the existing row is read, which makes the guard callback atomic with
the write (a FOR UPDATE cannot lock a row that does not exist yet)."""

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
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
from rag_harness_service.repositories.memory import MAX_EMBEDDING_DIM, _validate_chunks
from rag_harness_service.repositories.postgres import lexical
from rag_harness_service.repositories.postgres.legacy_scope import (
    classifications_readable_by,
    refuse_attributes,
)

if TYPE_CHECKING:
    from rag_harness_service.repositories.postgres.database import PostgresDatabase

_LOCK_SQL = "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))"

_SELECT_DOCUMENT = """
SELECT tenant_id, doc_id, owner_user_id, classification, source_name, embedding_model,
       embedding_dim, chunk_count, created_at, updated_at, analyzer_version, chunker_version
FROM rag.documents WHERE tenant_id = %s AND doc_id = %s
"""

_UPSERT_DOCUMENT = """
INSERT INTO rag.documents (tenant_id, doc_id, owner_user_id, classification, source_name,
                           embedding_model, embedding_dim, chunk_count, created_at, updated_at,
                           analyzer_version, chunker_version)
VALUES (%(tenant_id)s, %(doc_id)s, %(owner)s, %(classification)s, %(source_name)s, %(model)s,
        %(dim)s, %(chunk_count)s, %(now)s, %(now)s, %(analyzer_version)s, %(chunker_version)s)
ON CONFLICT (tenant_id, doc_id) DO UPDATE SET
    classification = EXCLUDED.classification,
    source_name = EXCLUDED.source_name,
    embedding_model = EXCLUDED.embedding_model,
    embedding_dim = EXCLUDED.embedding_dim,
    chunk_count = EXCLUDED.chunk_count,
    updated_at = EXCLUDED.updated_at,
    analyzer_version = EXCLUDED.analyzer_version,
    chunker_version = EXCLUDED.chunker_version
"""

_INSERT_CHUNK = """
INSERT INTO rag.chunks (tenant_id, doc_id, chunk_id, text, embedding, embedding_model,
                        embedding_dim, metadata, analyzer_version, term_count, parent_id)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""

_INSERT_PARENT = """
INSERT INTO rag.chunk_parents (tenant_id, doc_id, parent_id, text) VALUES (%s, %s, %s, %s)
"""

_SEARCH_SQL = """
SELECT c.doc_id, c.chunk_id, c.text, c.embedding, c.embedding_model, c.metadata,
       c.analyzer_version, c.term_count, c.parent_id, d.classification, {score} AS score
FROM rag.chunks c
JOIN rag.documents d ON d.tenant_id = c.tenant_id AND d.doc_id = c.doc_id
WHERE c.tenant_id = %(tenant)s AND c.embedding_model = %(model)s AND c.embedding_dim = %(dim)s
  AND d.classification = ANY(%(allowed)s::text[])
ORDER BY score DESC, c.chunk_id ASC
LIMIT %(k)s
"""
# A zero vector has no direction: cosine_distance is 0/0 = NaN, which Postgres sorts ABOVE every
# number, so it is guarded to 0.0 (parity with the in-memory reference).
_SCORE_COSINE = (
    "CASE WHEN vector_norm(c.embedding) = 0 THEN 0.0::float8 ELSE 1.0 - (c.embedding <=> %(q)s) END"
)
_SCORE_ZERO_QUERY = "0.0::float8"

_STALE_SQL = """
SELECT count(*) AS n
FROM rag.chunks c
JOIN rag.documents d ON d.tenant_id = c.tenant_id AND d.doc_id = c.doc_id
WHERE c.tenant_id = %s AND d.classification = ANY(%s::text[])
  AND (c.embedding_model, c.embedding_dim) <> (%s, %s)
"""


def _document_info(row: dict[str, Any]) -> DocumentInfo:
    return DocumentInfo(
        tenant_id=row["tenant_id"],
        doc_id=row["doc_id"],
        owner_user_id=row["owner_user_id"],
        classification=Classification(row["classification"]),
        source_name=row["source_name"],
        embedding_model=row["embedding_model"],
        embedding_dim=row["embedding_dim"],
        chunk_count=row["chunk_count"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        analyzer_version=row["analyzer_version"],
        chunker_version=row["chunker_version"],
    )


def _as_floats(vector: Any) -> tuple[float, ...]:
    """pgvector yields np.ndarray (registered adapter) or Vector; we want a float tuple."""
    values = vector.to_list() if isinstance(vector, Vector) else vector
    return tuple(float(x) for x in values)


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
        return None if row is None else _document_info(row)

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
    ) -> int:
        _validate_chunks(tenant_id, doc_id, chunks, parents, chunker_version)
        first = chunks[0]
        refuse_attributes("document", first.department, first.region, first.tags)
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
        return len(chunks)

    async def get_document(self, tenant_id: str, doc_id: str) -> DocumentInfo | None:
        async with self._db.tenant_tx(tenant_id) as cur:
            await cur.execute(_SELECT_DOCUMENT, (tenant_id, doc_id))
            row = await cur.fetchone()
        return None if row is None else _document_info(row)

    async def get_visible_document(
        self, tenant_id: str, doc_id: str, *, scope: VisibilityScope
    ) -> DocumentInfo | None:
        info = await self.get_document(tenant_id, doc_id)
        if info is None or info.classification not in classifications_readable_by(scope):
            return None
        return info

    async def visible_doc_ids(
        self, tenant_id: str, doc_ids: Sequence[str], *, scope: VisibilityScope
    ) -> frozenset[str]:
        readable = classifications_readable_by(scope)
        found: set[str] = set()
        async with self._db.tenant_tx(tenant_id) as cur:
            for doc_id in doc_ids:
                await cur.execute(_SELECT_DOCUMENT, (tenant_id, doc_id))
                row = await cur.fetchone()
                if row is not None and _document_info(row).classification in readable:
                    found.add(doc_id)
        return frozenset(found)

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
                "analyzer_version, chunker_version",
                (Classification(classification).value, datetime.now(UTC), tenant_id, doc_id),
            )
            row = await cur.fetchone()
        return None if row is None else _document_info(row)

    async def search(
        self,
        tenant_id: str,
        query_embedding: Sequence[float],
        *,
        embedding_model: str,
        scope: VisibilityScope,
        top_k: int,
    ) -> list[SearchHit]:
        allowed_classifications = classifications_readable_by(scope)
        dim = len(query_embedding)
        # An empty or oversized query can match no stored row (dimension 1..16000) and cannot be
        # sent as a pgvector value.
        if top_k <= 0 or not 1 <= dim <= MAX_EMBEDDING_DIM:
            return []
        query = np.asarray(query_embedding, dtype=float)
        zero_query = float(np.linalg.norm(query)) == 0.0
        statement = _SEARCH_SQL.format(score=_SCORE_ZERO_QUERY if zero_query else _SCORE_COSINE)
        params: dict[str, Any] = {
            "tenant": tenant_id,
            "model": embedding_model,
            "dim": dim,
            "allowed": sorted(c.value for c in allowed_classifications),
            "k": top_k,
        }
        if not zero_query:
            params["q"] = Vector(query.tolist())
        async with self._db.tenant_tx(tenant_id) as cur:
            await cur.execute(statement, params)
            rows = await cur.fetchall()
        return [
            SearchHit(
                chunk=ChunkRecord(
                    tenant_id=tenant_id,
                    doc_id=row["doc_id"],
                    chunk_id=row["chunk_id"],
                    text=row["text"],
                    embedding=_as_floats(row["embedding"]),
                    classification=Classification(row["classification"]),
                    metadata=row["metadata"],
                    embedding_model=row["embedding_model"],
                    analyzer_version=row["analyzer_version"],
                    term_count=row["term_count"],
                    parent_id=row["parent_id"],
                ),
                score=float(row["score"]),
                dense_score=float(row["score"]),
            )
            for row in rows
        ]

    async def count_stale_embeddings(
        self,
        tenant_id: str,
        *,
        embedding_model: str,
        embedding_dim: int,
        scope: VisibilityScope,
    ) -> int:
        allowed_classifications = classifications_readable_by(scope)
        async with self._db.tenant_tx(tenant_id) as cur:
            await cur.execute(
                _STALE_SQL,
                (
                    tenant_id,
                    sorted(c.value for c in allowed_classifications),
                    embedding_model,
                    embedding_dim,
                ),
            )
            row = await cur.fetchone()
        return int(row["n"])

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
        allowed_classifications = classifications_readable_by(scope)
        async with self._db.tenant_tx(tenant_id) as cur:
            return await lexical.search_lexical(
                cur,
                tenant_id,
                terms,
                analyzer_version=analyzer_version,
                embedding_model=embedding_model,
                query_embedding=query_embedding,
                allowed_classifications=allowed_classifications,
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
        allowed_classifications = classifications_readable_by(scope)
        async with self._db.tenant_tx(tenant_id) as cur:
            return await lexical.search_identifiers(
                cur,
                tenant_id,
                values,
                analyzer_version=analyzer_version,
                embedding_model=embedding_model,
                query_embedding=query_embedding,
                allowed_classifications=allowed_classifications,
                top_k=top_k,
            )

    async def get_parent_blocks(
        self,
        tenant_id: str,
        keys: Sequence[tuple[str, str]],
        *,
        scope: VisibilityScope,
    ) -> dict[tuple[str, str], str]:
        allowed_classifications = classifications_readable_by(scope)
        async with self._db.tenant_tx(tenant_id) as cur:
            return await lexical.get_parent_blocks(
                cur, tenant_id, keys, allowed_classifications=allowed_classifications
            )

    async def count_stale_analyzer(
        self,
        tenant_id: str,
        *,
        analyzer_version: str,
        embedding_model: str,
        embedding_dim: int,
        scope: VisibilityScope,
    ) -> int:
        allowed_classifications = classifications_readable_by(scope)
        async with self._db.tenant_tx(tenant_id) as cur:
            return await lexical.count_stale_analyzer(
                cur,
                tenant_id,
                analyzer_version=analyzer_version,
                embedding_model=embedding_model,
                embedding_dim=embedding_dim,
                allowed_classifications=allowed_classifications,
            )

    async def list_document_ids(
        self, tenant_id: str, *, after: str | None = None, limit: int = 1000
    ) -> list[str]:
        async with self._db.tenant_tx(tenant_id) as cur:
            return await lexical.list_document_ids(cur, tenant_id, after=after, limit=limit)

    async def count(self, tenant_id: str) -> int:
        async with self._db.tenant_tx(tenant_id) as cur:
            await cur.execute(
                "SELECT count(*) AS n FROM rag.chunks WHERE tenant_id = %s", (tenant_id,)
            )
            row = await cur.fetchone()
        return int(row["n"])
