"""Postgres lexical storage: the postings WRITE path and the maintenance listing.

Every function runs inside a tenant transaction opened by PostgresVectorRepository (RLS plus an
explicit tenant predicate). Every READ on behalf of a caller (the BM25 and identifier searches,
parent blocks, stale counts) lives in visible.py and takes the caller's visibility scope; nothing
here reads a protected table except `list_document_ids`, which is maintenance by design."""

from collections.abc import Sequence
from typing import Any

from rag_harness_service.models.domain import ChunkRecord

_INSERT_TERM = """
INSERT INTO rag.chunk_terms (tenant_id, doc_id, chunk_id, term, tf) VALUES (%s, %s, %s, %s, %s)
"""

_INSERT_IDENTIFIER = """
INSERT INTO rag.chunk_identifiers (tenant_id, doc_id, chunk_id, kind, value, count)
VALUES (%s, %s, %s, %s, %s, %s)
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
    """Write the postings of one document's chunks inside the upsert transaction. executemany,
    never COPY: COPY ... FROM STDIN does not apply the row-level-security policy the runtime role
    relies on. The chunks' old postings went with them (ON DELETE CASCADE)."""
    term_rows = [
        (tenant_id, doc_id, chunk.chunk_id, term, tf)
        for chunk in chunks
        for term, tf in chunk.terms.items()
    ]
    identifier_rows = [
        (tenant_id, doc_id, chunk.chunk_id, occurrence.kind, occurrence.value, occurrence.count)
        for chunk in chunks
        for occurrence in chunk.identifiers
    ]
    if term_rows:
        await cur.executemany(_INSERT_TERM, term_rows)
    if identifier_rows:
        await cur.executemany(_INSERT_IDENTIFIER, identifier_rows)


async def list_document_ids(
    cur: Any, tenant_id: str, *, after: str | None, limit: int
) -> list[str]:
    """Codepoint order, strictly after `after`. MAINTENANCE/EVAL ONLY: an existence oracle by
    design (any classification)."""
    if limit <= 0:
        return []
    await cur.execute(_DOCUMENT_IDS_SQL, (tenant_id, after, after, limit))
    return [row["doc_id"] for row in await cur.fetchall()]
