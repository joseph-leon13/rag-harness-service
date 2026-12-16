"""In-memory lexical index: the per-tenant inverted index behind the lexical and identifier legs,
and the lexical-adjacent reads.

`LexicalIndex` is owned by one InMemoryVectorRepository. Its upsert and delete hooks keep
`term -> {(doc_id, chunk_id): tf}` and `identifier value -> {(doc_id, chunk_id): count}` per
tenant; a search builds the VISIBLE chunk set (classification, embedding identity, analyzer
stamp) from the tenant's `doc_id -> _DocEntry` mapping and takes N, avgdl and every df from it
alone, dropping postings outside it: a document the caller cannot read never changes a score.
Results are sorted by `(-score, chunk_id, doc_id)`, the same canonical order the Postgres backend
applies after its SQL fetch.

The searches and reads take the tenant's mapping and run under the repository lock."""

import dataclasses
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import ChunkRecord, LexicalTerm, SearchHit
from rag_harness_service.retrieval.lexical.bm25 import idf, term_score, unique_terms

if TYPE_CHECKING:
    from rag_harness_service.repositories.base import Bm25Params
    from rag_harness_service.repositories.memory import _DocEntry

_ChunkKey = tuple[str, str]  # (doc_id, chunk_id)


def _cosine(chunk: ChunkRecord, query: np.ndarray, query_norm: float) -> float:
    """The dense score of the vector search: a zero-norm vector or query scores 0.0."""
    vector = np.asarray(chunk.embedding, dtype=float)
    norm = float(np.linalg.norm(vector))
    if norm == 0.0 or query_norm == 0.0:
        return 0.0
    return float(vector @ query) / (norm * query_norm)


def _visible_chunks(
    entries: Mapping[str, "_DocEntry"],
    *,
    analyzer_version: str,
    embedding_model: str,
    embedding_dim: int,
    allowed_classifications: frozenset[Classification],
) -> dict[_ChunkKey, ChunkRecord]:
    return {
        (entry.info.doc_id, chunk.chunk_id): chunk
        for entry in entries.values()
        if entry.info.classification in allowed_classifications
        and entry.info.embedding_model == embedding_model
        and entry.info.embedding_dim == embedding_dim
        and entry.info.analyzer_version == analyzer_version
        for chunk in entry.chunks
    }


def _hits(
    ranked: Sequence[tuple[_ChunkKey, float]],
    visible: Mapping[_ChunkKey, ChunkRecord],
    query_embedding: Sequence[float],
) -> list[SearchHit]:
    query = np.asarray(query_embedding, dtype=float)
    query_norm = float(np.linalg.norm(query))
    hits = []
    for key, score in ranked:
        chunk = visible[key]
        stripped = dataclasses.replace(chunk, terms={}, identifiers=())
        hits.append(
            SearchHit(chunk=stripped, score=score, dense_score=_cosine(chunk, query, query_norm))
        )
    return hits


class LexicalIndex:
    def __init__(self) -> None:
        self._terms: dict[str, dict[str, dict[_ChunkKey, int]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        self._values: dict[str, dict[str, dict[_ChunkKey, int]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        # what each document put into the two indexes, so a replacement or delete can undo it
        self._owned: dict[_ChunkKey, tuple[set[str], set[str]]] = {}  # (tenant, doc) -> (...)

    def index_document(self, tenant_id: str, doc_id: str, chunks: Sequence[ChunkRecord]) -> None:
        """Called under the repository lock after every upsert: replaces the document's postings."""
        self.remove_document(tenant_id, doc_id)
        terms = self._terms[tenant_id]
        values = self._values[tenant_id]
        for chunk in chunks:
            key = (doc_id, chunk.chunk_id)
            for term, tf in chunk.terms.items():
                terms[term][key] = tf
            for occurrence in chunk.identifiers:
                postings = values[occurrence.value]
                postings[key] = postings.get(key, 0) + occurrence.count
        self._owned[(tenant_id, doc_id)] = (
            {term for chunk in chunks for term in chunk.terms},
            {occurrence.value for chunk in chunks for occurrence in chunk.identifiers},
        )

    def remove_document(self, tenant_id: str, doc_id: str) -> None:
        """Called under the repository lock after every delete (and before a re-index)."""
        owned_terms, owned_values = self._owned.pop((tenant_id, doc_id), (set(), set()))
        for index, owned in (
            (self._terms[tenant_id], owned_terms),
            (self._values[tenant_id], owned_values),
        ):
            for item in owned:
                postings = index[item]
                for key in [key for key in postings if key[0] == doc_id]:
                    del postings[key]
                if not postings:
                    del index[item]

    def search_lexical(
        self,
        tenant_id: str,
        entries: Mapping[str, "_DocEntry"],
        terms: Sequence[LexicalTerm],
        *,
        analyzer_version: str,
        embedding_model: str,
        query_embedding: Sequence[float],
        allowed_classifications: frozenset[Classification],
        top_k: int,
        params: "Bm25Params",
    ) -> list[SearchHit]:
        if top_k <= 0 or not terms or not query_embedding:
            return []
        visible = _visible_chunks(
            entries,
            analyzer_version=analyzer_version,
            embedding_model=embedding_model,
            embedding_dim=len(query_embedding),
            allowed_classifications=allowed_classifications,
        )
        if not visible:
            return []
        total = len(visible)
        average_length = sum(chunk.term_count or 0 for chunk in visible.values()) / total
        postings = self._terms[tenant_id]
        scores: dict[_ChunkKey, float] = {}
        for group in unique_terms(terms):  # sorted key order, like the reference
            tfs: dict[_ChunkKey, int] = defaultdict(int)
            for member in set(group.members):
                for key, tf in postings.get(member, {}).items():
                    if key in visible:  # postings outside the visible set are dropped
                        tfs[key] += tf
            weight = idf(total, len(tfs))
            for key, tf in tfs.items():
                length = visible[key].term_count or 0
                scores[key] = scores.get(key, 0.0) + term_score(
                    weight, float(tf), length, average_length, k1=params.k1, b=params.b
                )
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0][1], item[0][0]))
        return _hits(ranked[:top_k], visible, query_embedding)

    def search_identifiers(
        self,
        tenant_id: str,
        entries: Mapping[str, "_DocEntry"],
        values: Sequence[str],
        *,
        analyzer_version: str,
        embedding_model: str,
        query_embedding: Sequence[float],
        allowed_classifications: frozenset[Classification],
        top_k: int,
    ) -> list[SearchHit]:
        if top_k <= 0 or not values or not query_embedding:
            return []
        visible = _visible_chunks(
            entries,
            analyzer_version=analyzer_version,
            embedding_model=embedding_model,
            embedding_dim=len(query_embedding),
            allowed_classifications=allowed_classifications,
        )
        distinct: dict[_ChunkKey, int] = defaultdict(int)
        occurrences: dict[_ChunkKey, int] = defaultdict(int)
        for value in set(values):
            for key, count in self._values[tenant_id].get(value, {}).items():
                if key in visible:
                    distinct[key] += 1
                    occurrences[key] += count
        ordered = sorted(
            distinct, key=lambda key: (-distinct[key], -occurrences[key], key[1], key[0])
        )[:top_k]
        return _hits([(key, float(distinct[key])) for key in ordered], visible, query_embedding)


def get_parent_blocks(
    entries: Mapping[str, "_DocEntry"],
    keys: Sequence[tuple[str, str]],
    *,
    allowed_classifications: frozenset[Classification],
) -> dict[tuple[str, str], str]:
    """READABLE documents only; an unknown document, an unreadable one and an unknown parent id
    are all simply absent from the result."""
    found: dict[tuple[str, str], str] = {}
    for doc_id, parent_id in keys:
        entry = entries.get(doc_id)
        if entry is None or entry.info.classification not in allowed_classifications:
            continue
        for parent in entry.parents:
            if parent.parent_id == parent_id:
                found[(doc_id, parent_id)] = parent.text
    return found


def count_stale_analyzer(
    entries: Mapping[str, "_DocEntry"],
    *,
    analyzer_version: str,
    embedding_model: str,
    embedding_dim: int,
    allowed_classifications: frozenset[Classification],
) -> int:
    """Chunks of readable documents that search could reach (same model and dimension) but whose
    analyzer stamp differs from `analyzer_version`; an unstamped (None) document counts."""
    return sum(
        entry.info.chunk_count
        for entry in entries.values()
        if entry.info.classification in allowed_classifications
        and (entry.info.embedding_model, entry.info.embedding_dim)
        == (embedding_model, embedding_dim)
        and entry.info.analyzer_version != analyzer_version
    )


def list_document_ids(
    entries: Mapping[str, "_DocEntry"], *, after: str | None, limit: int
) -> list[str]:
    """Codepoint order (Python's str order). A Postgres implementation MUST compare and order with
    COLLATE "C": the default collation sorts letters case-insensitively and may ignore '.', '_'
    and '-', so keyset pagination would skip or repeat ids."""
    if limit <= 0:
        return []
    ordered = sorted(doc_id for doc_id in entries if after is None or doc_id > after)
    return ordered[:limit]
