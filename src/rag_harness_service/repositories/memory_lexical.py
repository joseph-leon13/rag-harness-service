"""In-memory lexical index: the hooks the vector repository calls on upsert and delete, and the
lexical-adjacent reads. Phase 0 (this file): the hooks store nothing (the repository keeps every
full ChunkRecord, terms and identifiers included, so slice L can build its index from them) and
the two BM25/identifier searches raise `NotImplementedError("slice L")`. Slice L owns this file.

The reads take the tenant's `doc_id -> _DocEntry` mapping and run under the repository lock."""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import ChunkRecord, LexicalTerm, SearchHit

if TYPE_CHECKING:
    from rag_harness_service.repositories.base import Bm25Params
    from rag_harness_service.repositories.memory import _DocEntry


def index_document(tenant_id: str, doc_id: str, chunks: Sequence[ChunkRecord]) -> None:
    """Called under the repository lock after every upsert. Slice L maintains its structures."""


def remove_document(tenant_id: str, doc_id: str) -> None:
    """Called under the repository lock after every delete. Slice L drops its structures."""


def search_lexical(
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
    raise NotImplementedError("slice L")


def search_identifiers(
    entries: Mapping[str, "_DocEntry"],
    values: Sequence[str],
    *,
    analyzer_version: str,
    embedding_model: str,
    query_embedding: Sequence[float],
    allowed_classifications: frozenset[Classification],
    top_k: int,
) -> list[SearchHit]:
    raise NotImplementedError("slice L")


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
