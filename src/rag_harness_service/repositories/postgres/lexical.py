"""Postgres lexical storage: postings writes and the lexical-adjacent reads.

Every function runs inside a tenant transaction opened by PostgresVectorRepository (RLS plus an
explicit tenant predicate). Hits never select postings: a search returns the chunk, never its
terms or identifiers.

`insert_index_rows` is a LOUD stub: it raises when any chunk carries terms or identifiers, so a
caller that indexes before the search legs exist fails instead of silently dropping the postings.
The two searches raise too; the lexical slice replaces all three."""

from collections.abc import Sequence
from typing import Any

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import ChunkRecord, LexicalTerm, SearchHit
from rag_harness_service.repositories.base import Bm25Params

_PARENTS_SQL = """
SELECT p.doc_id, p.parent_id, p.text
FROM rag.chunk_parents p
JOIN rag.documents d ON d.tenant_id = p.tenant_id AND d.doc_id = p.doc_id
WHERE p.tenant_id = %(tenant)s
  AND d.classification = ANY(%(allowed)s::text[])
  AND (p.doc_id, p.parent_id) IN (SELECT * FROM unnest(%(doc_ids)s::text[], %(parent_ids)s::text[]))
"""

_STALE_ANALYZER_SQL = """
SELECT count(*) AS n
FROM rag.chunks c
JOIN rag.documents d ON d.tenant_id = c.tenant_id AND d.doc_id = c.doc_id
WHERE c.tenant_id = %s AND d.classification = ANY(%s::text[])
  AND c.embedding_model = %s AND c.embedding_dim = %s
  AND c.analyzer_version IS DISTINCT FROM %s
"""

# COLLATE "C" on both the comparison and the order: the default collation sorts letters
# case-insensitively and may ignore '.', '_' and '-', so keyset pagination would skip or repeat
# ids. "C" is codepoint order for the ASCII ids this service accepts, equal to Python's str order.
_DOCUMENT_IDS_SQL = """
SELECT doc_id FROM rag.documents
WHERE tenant_id = %s AND (%s::text IS NULL OR doc_id COLLATE "C" > %s::text COLLATE "C")
ORDER BY doc_id COLLATE "C"
LIMIT %s
"""


async def insert_index_rows(
    cur: Any, tenant_id: str, doc_id: str, chunks: Sequence[ChunkRecord]
) -> None:
    """Write the postings of one document's chunks inside the upsert transaction."""
    if any(chunk.terms or chunk.identifiers for chunk in chunks):
        raise NotImplementedError("slice L")


async def search_lexical(
    cur: Any,
    tenant_id: str,
    terms: Sequence[LexicalTerm],
    *,
    analyzer_version: str,
    embedding_model: str,
    query_embedding: Sequence[float],
    allowed_classifications: frozenset[Classification],
    top_k: int,
    params: Bm25Params,
) -> list[SearchHit]:
    raise NotImplementedError("slice L")


async def search_identifiers(
    cur: Any,
    tenant_id: str,
    values: Sequence[str],
    *,
    analyzer_version: str,
    embedding_model: str,
    query_embedding: Sequence[float],
    allowed_classifications: frozenset[Classification],
    top_k: int,
) -> list[SearchHit]:
    raise NotImplementedError("slice L")


async def get_parent_blocks(
    cur: Any,
    tenant_id: str,
    keys: Sequence[tuple[str, str]],
    *,
    allowed_classifications: frozenset[Classification],
) -> dict[tuple[str, str], str]:
    """READABLE documents only; an unknown document, an unreadable one and an unknown parent id
    are all simply absent from the result (no existence oracle)."""
    if not keys:
        return {}
    await cur.execute(
        _PARENTS_SQL,
        {
            "tenant": tenant_id,
            "allowed": sorted(c.value for c in allowed_classifications),
            "doc_ids": [doc_id for doc_id, _ in keys],
            "parent_ids": [parent_id for _, parent_id in keys],
        },
    )
    return {(row["doc_id"], row["parent_id"]): row["text"] for row in await cur.fetchall()}


async def count_stale_analyzer(
    cur: Any,
    tenant_id: str,
    *,
    analyzer_version: str,
    embedding_model: str,
    embedding_dim: int,
    allowed_classifications: frozenset[Classification],
) -> int:
    """Readable chunks that search could reach (same model and dimension) whose analyzer stamp
    differs from `analyzer_version`; an unstamped (NULL) chunk counts."""
    await cur.execute(
        _STALE_ANALYZER_SQL,
        (
            tenant_id,
            sorted(c.value for c in allowed_classifications),
            embedding_model,
            embedding_dim,
            analyzer_version,
        ),
    )
    row = await cur.fetchone()
    return int(row["n"])


async def list_document_ids(
    cur: Any, tenant_id: str, *, after: str | None, limit: int
) -> list[str]:
    """Codepoint order, strictly after `after`. MAINTENANCE/EVAL ONLY: an existence oracle by
    design (any classification)."""
    if limit <= 0:
        return []
    await cur.execute(_DOCUMENT_IDS_SQL, (tenant_id, after, after, limit))
    return [row["doc_id"] for row in await cur.fetchall()]
