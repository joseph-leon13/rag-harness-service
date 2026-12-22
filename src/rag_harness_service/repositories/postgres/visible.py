"""The ONE place Postgres reads documents, chunks and postings on behalf of a caller.

Every statement here is built from the caller's `VisibilityScope`: the scope's SQL fragment (a
function of the policy only; the caller's values are array parameters) sits in the WHERE clause of
the documents row that gates the read, so the filter runs BEFORE ranking, counting and LIMIT. A
document the caller cannot read therefore never reaches a ranking, a statistic or a count.

The lexical statements start from a `visible` CTE (tenant, scope, embedding identity, analyzer
stamp) and take every BM25 statistic from it alone: N and avgdl from its rows, df from the
postings that join to it. Visibility is decided on the DOCUMENT row only (never on chunks or
postings), so a classification or attribute change applies to search immediately.

A gate (tests/pg/test_pg_visible_gate.py) makes this module the only one in
`repositories/postgres/` that reads `rag.chunks`, the posting tables or `rag.documents`, except for
the few named statements that are unscoped by design (listed in the gate)."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from pgvector import Vector

from rag_harness_service.authz.scope import VisibilityScope
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import (
    ChunkRecord,
    DocumentInfo,
    LexicalTerm,
    SearchHit,
)
from rag_harness_service.repositories.base import Bm25Params
from rag_harness_service.repositories.memory import MAX_EMBEDDING_DIM
from rag_harness_service.retrieval.lexical.bm25 import unique_terms

# Rows fetched past top_k before the canonical Python sort. SQL and Python can differ by a float
# ulp near tied scores, so the SQL cut alone could keep a different chunk than the Python order;
# the margin lets that sort make the final cut.
FETCH_MARGIN = 16

# A zero vector has no direction: cosine_distance is 0/0 = NaN, which Postgres sorts ABOVE every
# number, so it is guarded to 0.0 (parity with the in-memory reference).
SCORE_COSINE = (
    "CASE WHEN vector_norm(c.embedding) = 0 THEN 0.0::float8 ELSE 1.0 - (c.embedding <=> %(q)s) END"
)
SCORE_ZERO_QUERY = "0.0::float8"

# `{scope}` is the slot the scope's fragment is formatted into; the gate requires it in every
# statement that reads a protected table. `{score}` / `{cosine}` are the dense expressions.

_SEARCH_SQL = """
SELECT c.doc_id, c.chunk_id, c.text, c.embedding, c.embedding_model, c.metadata,
       c.analyzer_version, c.term_count, c.parent_id,
       d.classification, d.department, d.region, d.tags, {score} AS score
FROM rag.chunks c
JOIN rag.documents d ON d.tenant_id = c.tenant_id AND d.doc_id = c.doc_id
WHERE c.tenant_id = %(tenant)s AND c.embedding_model = %(model)s AND c.embedding_dim = %(dim)s
  AND {scope}
ORDER BY score DESC, c.chunk_id ASC
LIMIT %(k)s
"""

_VISIBLE_CTE = """
visible AS MATERIALIZED (
  SELECT c.doc_id, c.chunk_id, c.term_count,
         d.classification, d.department, d.region, d.tags
  FROM rag.chunks c
  JOIN rag.documents d ON d.tenant_id = c.tenant_id AND d.doc_id = c.doc_id
  WHERE c.tenant_id = %(tenant)s AND c.embedding_model = %(model)s AND c.embedding_dim = %(dim)s
    AND c.analyzer_version = %(av)s AND {scope})
"""

# q maps each member token to its group key. Postings are summed per (chunk, group): a synonym
# group's tf is the sum of its members' tfs, and its df counts chunks containing ANY member. The
# per-group sum runs in sorted key order (the reference's order) under COLLATE "C".
# stats and df are MATERIALIZED: each is read once, so the planner would inline it, and its row
# estimate for postings is so low that it then recomputes both for every matching row.
_LEXICAL_SQL = (
    """
WITH q AS (
  SELECT * FROM unnest(%(keys)s::text[], %(members)s::text[]) AS q(term_key, term)),
"""
    + _VISIBLE_CTE
    + """,
stats AS MATERIALIZED (SELECT count(*)::float8 AS n, avg(term_count)::float8 AS avgdl FROM visible),
postings AS (
  SELECT v.doc_id, v.chunk_id, v.term_count, q.term_key, sum(t.tf)::float8 AS tf
  FROM rag.chunk_terms t
  JOIN q ON q.term = t.term
  JOIN visible v ON v.doc_id = t.doc_id AND v.chunk_id = t.chunk_id
  WHERE t.tenant_id = %(tenant)s
  GROUP BY v.doc_id, v.chunk_id, v.term_count, q.term_key),
df AS MATERIALIZED (SELECT term_key, count(*)::float8 AS df FROM postings GROUP BY term_key),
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
       c.analyzer_version, c.term_count, c.parent_id,
       v.classification, v.department, v.region, v.tags, sc.score,
       {cosine} AS dense_score
FROM scored sc
JOIN visible v ON v.doc_id = sc.doc_id AND v.chunk_id = sc.chunk_id
JOIN rag.chunks c ON c.tenant_id = %(tenant)s AND c.doc_id = sc.doc_id AND c.chunk_id = sc.chunk_id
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
       c.analyzer_version, c.term_count, c.parent_id,
       v.classification, v.department, v.region, v.tags,
       m.distinct_values::float8 AS score, {cosine} AS dense_score
FROM matched m
JOIN visible v ON v.doc_id = m.doc_id AND v.chunk_id = m.chunk_id
JOIN rag.chunks c ON c.tenant_id = %(tenant)s AND c.doc_id = m.doc_id AND c.chunk_id = m.chunk_id
ORDER BY m.distinct_values DESC, m.occurrences DESC, c.chunk_id ASC, c.doc_id ASC
"""
)

_PARENTS_SQL = """
SELECT p.doc_id, p.parent_id, p.text
FROM rag.chunk_parents p
JOIN rag.documents d ON d.tenant_id = p.tenant_id AND d.doc_id = p.doc_id
WHERE p.tenant_id = %(tenant)s
  AND {scope}
  AND (p.doc_id, p.parent_id) IN (SELECT * FROM unnest(%(doc_ids)s::text[], %(parent_ids)s::text[]))
"""

STALE_EMBEDDINGS_SQL = """
SELECT count(*) AS n
FROM rag.chunks c
JOIN rag.documents d ON d.tenant_id = c.tenant_id AND d.doc_id = c.doc_id
WHERE c.tenant_id = %(tenant)s AND {scope}
  AND (c.embedding_model, c.embedding_dim) <> (%(model)s, %(dim)s)
"""

STALE_ANALYZER_SQL = """
SELECT count(*) AS n
FROM rag.chunks c
JOIN rag.documents d ON d.tenant_id = c.tenant_id AND d.doc_id = c.doc_id
WHERE c.tenant_id = %(tenant)s AND {scope}
  AND c.embedding_model = %(model)s AND c.embedding_dim = %(dim)s
  AND c.analyzer_version IS DISTINCT FROM %(av)s
"""

_VISIBLE_DOCUMENT_SQL = """
SELECT d.tenant_id, d.doc_id, d.owner_user_id, d.classification, d.source_name,
       d.embedding_model, d.embedding_dim, d.chunk_count, d.created_at, d.updated_at,
       d.analyzer_version, d.chunker_version, d.department, d.region, d.tags
FROM rag.documents d
WHERE d.tenant_id = %(tenant)s AND d.doc_id = %(doc_id)s AND {scope}
"""

_VISIBLE_DOC_IDS_SQL = """
SELECT d.doc_id
FROM rag.documents d
WHERE d.tenant_id = %(tenant)s AND d.doc_id = ANY(%(doc_ids)s::text[]) AND {scope}
"""


def _statement(
    template: str, scope: VisibilityScope, params: dict[str, Any], **slots: str
) -> tuple[str, dict[str, Any]]:
    """The statement text and the parameters it runs with: the scope's fragment is formatted into
    the `{scope}` slot and its array parameters join the statement's own."""
    fragment = scope.sql("d")
    clash = fragment.params.keys() & params.keys()
    if clash:
        raise ValueError(f"statement parameters shadow the scope's: {sorted(clash)}")
    return template.format(scope=fragment.text, **slots), {**params, **fragment.params}


def as_floats(vector: Any) -> tuple[float, ...]:
    """pgvector yields np.ndarray (registered adapter) or Vector; we want a float tuple."""
    values = vector.to_list() if isinstance(vector, Vector) else vector
    return tuple(float(x) for x in values)


def document_info(row: dict[str, Any]) -> DocumentInfo:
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
        department=row["department"],
        region=row["region"],
        tags=frozenset(row["tags"]),
    )


def _hit(tenant_id: str, row: dict[str, Any]) -> SearchHit:
    score = float(row["score"])
    return SearchHit(
        chunk=ChunkRecord(
            tenant_id=tenant_id,
            doc_id=row["doc_id"],
            chunk_id=row["chunk_id"],
            text=row["text"],
            embedding=as_floats(row["embedding"]),
            classification=Classification(row["classification"]),
            metadata=row["metadata"],
            embedding_model=row["embedding_model"],
            analyzer_version=row["analyzer_version"],
            term_count=row["term_count"],
            parent_id=row["parent_id"],
            department=row["department"],
            region=row["region"],
            tags=frozenset(row["tags"]),
        ),
        score=score,
        dense_score=float(row["dense_score"]) if "dense_score" in row else score,
    )


def _canonical_key(hit: SearchHit) -> tuple[float, str, str]:
    return (-hit.score, hit.chunk.chunk_id, hit.chunk.doc_id)


def dense_params(
    query_embedding: Sequence[float],
) -> tuple[str, dict[str, Any]] | None:
    """The cosine expression of the vector search (one source of truth) and its parameter, or
    None when the query cannot match any stored row (empty or oversized)."""
    if not 1 <= len(query_embedding) <= MAX_EMBEDDING_DIM:
        return None
    query = np.asarray(query_embedding, dtype=float)
    if float(np.linalg.norm(query)) == 0.0:
        return SCORE_ZERO_QUERY, {}
    return SCORE_COSINE, {"q": Vector(query.tolist())}


def _visible_params(
    tenant_id: str, *, analyzer_version: str, embedding_model: str, dim: int
) -> dict[str, Any]:
    return {"tenant": tenant_id, "model": embedding_model, "dim": dim, "av": analyzer_version}


async def search_dense(
    cur: Any,
    tenant_id: str,
    query_embedding: Sequence[float],
    *,
    embedding_model: str,
    scope: VisibilityScope,
    top_k: int,
) -> list[SearchHit]:
    dense = dense_params(query_embedding)
    if top_k <= 0 or dense is None:
        return []
    score, dense_args = dense
    text, arguments = _statement(
        _SEARCH_SQL,
        scope,
        {
            "tenant": tenant_id,
            "model": embedding_model,
            "dim": len(query_embedding),
            "k": top_k,
            **dense_args,
        },
        score=score,
    )
    await cur.execute(text, arguments)
    return [_hit(tenant_id, row) for row in await cur.fetchall()]


async def search_lexical(
    cur: Any,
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
    groups = unique_terms(terms)
    dense = dense_params(query_embedding)
    if top_k <= 0 or not groups or dense is None:
        return []
    cosine, dense_args = dense
    keys: list[str] = []
    members: list[str] = []
    for group in groups:
        for member in sorted(set(group.members)):
            keys.append(group.key)
            members.append(member)
    text, arguments = _statement(
        _LEXICAL_SQL,
        scope,
        {
            **_visible_params(
                tenant_id,
                analyzer_version=analyzer_version,
                embedding_model=embedding_model,
                dim=len(query_embedding),
            ),
            **dense_args,
            "keys": keys,
            "members": members,
            "k1": params.k1,
            "b": params.b,
            "fetch": top_k + FETCH_MARGIN,
        },
        cosine=cosine,
    )
    await cur.execute(text, arguments)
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
    scope: VisibilityScope,
    top_k: int,
) -> list[SearchHit]:
    distinct_values = sorted(set(values))
    dense = dense_params(query_embedding)
    if top_k <= 0 or not distinct_values or dense is None:
        return []
    cosine, dense_args = dense
    text, arguments = _statement(
        _IDENTIFIER_SQL,
        scope,
        {
            **_visible_params(
                tenant_id,
                analyzer_version=analyzer_version,
                embedding_model=embedding_model,
                dim=len(query_embedding),
            ),
            **dense_args,
            "values": distinct_values,
            "k": top_k,
        },
        cosine=cosine,
    )
    await cur.execute(text, arguments)
    return [_hit(tenant_id, row) for row in await cur.fetchall()]


async def get_parent_blocks(
    cur: Any, tenant_id: str, keys: Sequence[tuple[str, str]], *, scope: VisibilityScope
) -> dict[tuple[str, str], str]:
    """READABLE documents only; an unknown document, an unreadable one and an unknown parent id
    are all simply absent from the result (no existence oracle)."""
    if not keys:
        return {}
    text, arguments = _statement(
        _PARENTS_SQL,
        scope,
        {
            "tenant": tenant_id,
            "doc_ids": [doc_id for doc_id, _ in keys],
            "parent_ids": [parent_id for _, parent_id in keys],
        },
    )
    await cur.execute(text, arguments)
    return {(row["doc_id"], row["parent_id"]): row["text"] for row in await cur.fetchall()}


async def count_stale_embeddings(
    cur: Any,
    tenant_id: str,
    *,
    embedding_model: str,
    embedding_dim: int,
    scope: VisibilityScope,
) -> int:
    text, arguments = _statement(
        STALE_EMBEDDINGS_SQL,
        scope,
        {"tenant": tenant_id, "model": embedding_model, "dim": embedding_dim},
    )
    await cur.execute(text, arguments)
    return int((await cur.fetchone())["n"])


async def count_stale_analyzer(
    cur: Any,
    tenant_id: str,
    *,
    analyzer_version: str,
    embedding_model: str,
    embedding_dim: int,
    scope: VisibilityScope,
) -> int:
    """Readable chunks that search could reach (same model and dimension) whose analyzer stamp
    differs from `analyzer_version`; an unstamped (NULL) chunk counts."""
    text, arguments = _statement(
        STALE_ANALYZER_SQL,
        scope,
        {
            "tenant": tenant_id,
            "model": embedding_model,
            "dim": embedding_dim,
            "av": analyzer_version,
        },
    )
    await cur.execute(text, arguments)
    return int((await cur.fetchone())["n"])


async def get_visible_document(
    cur: Any, tenant_id: str, doc_id: str, *, scope: VisibilityScope
) -> DocumentInfo | None:
    text, arguments = _statement(
        _VISIBLE_DOCUMENT_SQL, scope, {"tenant": tenant_id, "doc_id": doc_id}
    )
    await cur.execute(text, arguments)
    row = await cur.fetchone()
    return None if row is None else document_info(row)


async def visible_doc_ids(
    cur: Any, tenant_id: str, doc_ids: Sequence[str], *, scope: VisibilityScope
) -> frozenset[str]:
    if not doc_ids:
        return frozenset()
    text, arguments = _statement(
        _VISIBLE_DOC_IDS_SQL, scope, {"tenant": tenant_id, "doc_ids": sorted(set(doc_ids))}
    )
    await cur.execute(text, arguments)
    return frozenset(row["doc_id"] for row in await cur.fetchall())
