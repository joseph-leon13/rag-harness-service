"""Postgres lexical storage: postings writes, the BM25 and identifier searches, and the
lexical-adjacent reads.

Every function runs inside a tenant transaction opened by PostgresVectorRepository (RLS plus an
explicit tenant predicate). Hits never select postings: a search returns the chunk, never its
terms or identifiers.

Both searches start from a `visible` CTE (tenant, document classification, embedding identity,
analyzer stamp) and take every statistic from it alone: N and avgdl from its rows, df from the
postings that join to it. The classification filter therefore sits BEFORE ranking and LIMIT, and
a document the caller cannot read never changes a score."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from pgvector import Vector

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import ChunkRecord, LexicalTerm, SearchHit
from rag_harness_service.repositories.base import Bm25Params
from rag_harness_service.repositories.memory import MAX_EMBEDDING_DIM
from rag_harness_service.retrieval.lexical.bm25 import unique_terms

# Rows fetched past top_k before the canonical Python sort. SQL and Python can differ by a float
# ulp near tied scores, so the SQL cut alone could keep a different chunk than the Python order;
# the margin lets that sort make the final cut.
FETCH_MARGIN = 16

_INSERT_TERM = """
INSERT INTO rag.chunk_terms (tenant_id, doc_id, chunk_id, term, tf) VALUES (%s, %s, %s, %s, %s)
"""

_INSERT_IDENTIFIER = """
INSERT INTO rag.chunk_identifiers (tenant_id, doc_id, chunk_id, kind, value, count)
VALUES (%s, %s, %s, %s, %s, %s)
"""

_VISIBLE_CTE = """
visible AS MATERIALIZED (
  SELECT c.doc_id, c.chunk_id, c.term_count
  FROM rag.chunks c
  JOIN rag.documents d ON d.tenant_id = c.tenant_id AND d.doc_id = c.doc_id
  WHERE c.tenant_id = %(tenant)s AND c.embedding_model = %(model)s AND c.embedding_dim = %(dim)s
    AND c.analyzer_version = %(av)s AND d.classification = ANY(%(allowed)s::text[]))
"""

# q maps each member token to its group key. Postings are summed per (chunk, group): a synonym
# group's tf is the sum of its members' tfs, and its df counts chunks containing ANY member. The
# per-group sum runs in sorted key order (the reference's order) under COLLATE "C".
_LEXICAL_SQL = (
    """
WITH q AS (
  SELECT * FROM unnest(%(keys)s::text[], %(members)s::text[]) AS q(term_key, term)),
"""
    + _VISIBLE_CTE
    + """,
stats AS (SELECT count(*)::float8 AS n, avg(term_count)::float8 AS avgdl FROM visible),
postings AS (
  SELECT v.doc_id, v.chunk_id, v.term_count, q.term_key, sum(t.tf)::float8 AS tf
  FROM rag.chunk_terms t
  JOIN q ON q.term = t.term
  JOIN visible v ON v.doc_id = t.doc_id AND v.chunk_id = t.chunk_id
  WHERE t.tenant_id = %(tenant)s
  GROUP BY v.doc_id, v.chunk_id, v.term_count, q.term_key),
df AS (SELECT term_key, count(*)::float8 AS df FROM postings GROUP BY term_key),
scored AS (
  SELECT p.doc_id, p.chunk_id,
         sum(ln(1.0 + (s.n - df.df + 0.5) / (df.df + 0.5)) * p.tf * (%(k1)s + 1.0)
             / (p.tf + %(k1)s * (1.0 - %(b)s + %(b)s * p.term_count / s.avgdl))
             ORDER BY p.term_key COLLATE "C") AS score
  FROM postings p JOIN df USING (term_key) CROSS JOIN stats s
  GROUP BY p.doc_id, p.chunk_id
  ORDER BY score DESC, p.chunk_id ASC, p.doc_id ASC
  LIMIT %(fetch)s)
SELECT c.doc_id, c.chunk_id, c.text, c.embedding, c.embedding_model, c.metadata,
       c.analyzer_version, c.term_count, c.parent_id, d.classification, sc.score,
       {cosine} AS dense_score
FROM scored sc
JOIN rag.chunks c ON c.tenant_id = %(tenant)s AND c.doc_id = sc.doc_id AND c.chunk_id = sc.chunk_id
JOIN rag.documents d ON d.tenant_id = c.tenant_id AND d.doc_id = c.doc_id
"""
)

# Per chunk: DISTINCT matched values (the score), then total occurrences, then chunk_id. The
# order and LIMIT are integers, so SQL alone decides them.
_IDENTIFIER_SQL = (
    "WITH "
    + _VISIBLE_CTE
    + """,
matched AS (
  SELECT v.doc_id, v.chunk_id, count(DISTINCT i.value) AS distinct_values,
         sum(i.count)::bigint AS occurrences
  FROM rag.chunk_identifiers i
  JOIN visible v ON v.doc_id = i.doc_id AND v.chunk_id = i.chunk_id
  WHERE i.tenant_id = %(tenant)s AND i.value = ANY(%(values)s::text[])
  GROUP BY v.doc_id, v.chunk_id
  ORDER BY distinct_values DESC, occurrences DESC, v.chunk_id ASC, v.doc_id ASC
  LIMIT %(k)s)
SELECT c.doc_id, c.chunk_id, c.text, c.embedding, c.embedding_model, c.metadata,
       c.analyzer_version, c.term_count, c.parent_id, d.classification,
       m.distinct_values::float8 AS score, {cosine} AS dense_score
FROM matched m
JOIN rag.chunks c ON c.tenant_id = %(tenant)s AND c.doc_id = m.doc_id AND c.chunk_id = m.chunk_id
JOIN rag.documents d ON d.tenant_id = c.tenant_id AND d.doc_id = c.doc_id
ORDER BY m.distinct_values DESC, m.occurrences DESC, c.chunk_id ASC, c.doc_id ASC
"""
)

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


def _canonical_key(hit: SearchHit) -> tuple[float, str, str]:
    return (-hit.score, hit.chunk.chunk_id, hit.chunk.doc_id)


def _dense_params(
    query_embedding: Sequence[float],
) -> tuple[str, dict[str, Any]] | None:
    """The cosine expression of the vector search (one source of truth) and its parameter, or
    None when the query cannot match any stored row (empty or oversized)."""
    # Imported late: vector.py imports this module at load time.
    from rag_harness_service.repositories.postgres.vector import (  # noqa: PLC0415
        _SCORE_COSINE,
        _SCORE_ZERO_QUERY,
    )

    if not 1 <= len(query_embedding) <= MAX_EMBEDDING_DIM:
        return None
    query = np.asarray(query_embedding, dtype=float)
    if float(np.linalg.norm(query)) == 0.0:
        return _SCORE_ZERO_QUERY, {}
    return _SCORE_COSINE, {"q": Vector(query.tolist())}


def _hit(tenant_id: str, row: dict[str, Any]) -> SearchHit:
    from rag_harness_service.repositories.postgres.vector import _as_floats  # noqa: PLC0415

    return SearchHit(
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
        dense_score=float(row["dense_score"]),
    )


def _visible_params(
    tenant_id: str,
    *,
    analyzer_version: str,
    embedding_model: str,
    query_embedding: Sequence[float],
    allowed_classifications: frozenset[Classification],
) -> dict[str, Any]:
    return {
        "tenant": tenant_id,
        "model": embedding_model,
        "dim": len(query_embedding),
        "av": analyzer_version,
        "allowed": sorted(c.value for c in allowed_classifications),
    }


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
    groups = unique_terms(terms)
    dense = _dense_params(query_embedding)
    if top_k <= 0 or not groups or dense is None:
        return []
    cosine, dense_args = dense
    keys: list[str] = []
    members: list[str] = []
    for group in groups:
        for member in sorted(set(group.members)):
            keys.append(group.key)
            members.append(member)
    arguments = {
        **_visible_params(
            tenant_id,
            analyzer_version=analyzer_version,
            embedding_model=embedding_model,
            query_embedding=query_embedding,
            allowed_classifications=allowed_classifications,
        ),
        **dense_args,
        "keys": keys,
        "members": members,
        "k1": params.k1,
        "b": params.b,
        "fetch": top_k + FETCH_MARGIN,
    }
    await cur.execute(_LEXICAL_SQL.format(cosine=cosine), arguments)
    hits = [_hit(tenant_id, row) for row in await cur.fetchall()]
    # One sort authority: SQL fetched a margin past top_k so that an ulp difference between its
    # float arithmetic and Python's cannot change WHICH chunks cross the k boundary; this sort
    # decides the order and the cut.
    hits.sort(key=_canonical_key)
    return hits[:top_k]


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
    distinct_values = sorted(set(values))
    dense = _dense_params(query_embedding)
    if top_k <= 0 or not distinct_values or dense is None:
        return []
    cosine, dense_args = dense
    arguments = {
        **_visible_params(
            tenant_id,
            analyzer_version=analyzer_version,
            embedding_model=embedding_model,
            query_embedding=query_embedding,
            allowed_classifications=allowed_classifications,
        ),
        **dense_args,
        "values": distinct_values,
        "k": top_k,
    }
    await cur.execute(_IDENTIFIER_SQL.format(cosine=cosine), arguments)
    return [_hit(tenant_id, row) for row in await cur.fetchall()]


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
