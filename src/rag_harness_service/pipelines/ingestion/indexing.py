"""The ONE indexing path: text -> chunks (+ lexical data) -> embeddings -> a document upsert.

The ingestion service (after it has parsed an upload) and the eval runner (which already holds
text) both index through `index_document`, so a benchmark measures exactly the chunks, metadata
and embedding identity the service would have stored. There is no second copy of this logic.
"""

import asyncio
from collections.abc import Mapping
from typing import Any

from langchain_core.embeddings import Embeddings

from rag_harness_service.core.config import Settings
from rag_harness_service.core.exceptions import IngestionError, ServiceError
from rag_harness_service.core.resilience import CircuitBreaker
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.domain_profile.schema import LoadedProfile
from rag_harness_service.gateway.embeddings import build_embedder
from rag_harness_service.gateway.errors import upstream_failure
from rag_harness_service.gateway.types import ModelProvider
from rag_harness_service.models.domain import ChunkRecord, ParentBlock
from rag_harness_service.pipelines.ingestion.chunkers import Splitter, chunker_for
from rag_harness_service.pipelines.ingestion.chunking import chunk_text
from rag_harness_service.pipelines.ingestion.contracts import Chunker, ChunkPlan
from rag_harness_service.pipelines.ingestion.embedding import embed_in_batches
from rag_harness_service.repositories.base import DocumentGuard, VectorRepository
from rag_harness_service.retrieval.lexical.analyzer import ProfileAnalyzer


def _analyze(analyzer: ProfileAnalyzer, plan: ChunkPlan) -> list[dict[str, Any]]:
    """Per chunk, the lexical fields of its ChunkRecord (synchronous and CPU-bound)."""
    out: list[dict[str, Any]] = []
    for draft in plan.chunks:
        terms, term_count = analyzer.term_frequencies(draft.text)
        out.append(
            {
                "analyzer_version": analyzer.version,
                "terms": terms,
                "term_count": term_count,
                "identifiers": analyzer.identifiers(draft.text),
            }
        )
    return out


async def build_document_index(
    *,
    tenant_id: str,
    doc_id: str,
    text: str,
    media_type: str,
    classification: Classification,
    base_metadata: Mapping[str, str],
    chunker: Chunker,
    analyzer: ProfileAnalyzer | None,
    embeddings: Embeddings,
    embedding_alias: str,
    embedding_model: str,
    batch_size: int,
    concurrency: int,
    breaker: CircuitBreaker | None = None,
    department: str | None = None,
    region: str | None = None,
    tags: frozenset[str] = frozenset(),
) -> tuple[list[ChunkRecord], list[ParentBlock], str]:
    """text -> (chunk records, parent blocks, chunker version). Chunk ids are
    `<doc_id>#<index:05d>`. With an analyzer every record carries its terms, term_count,
    identifiers and the analyzer version; without one none does.

    Raises IngestionError for blank text or no chunks, a ServiceError for a failed embedding call
    (an unclassified failure becomes an UpstreamModelError named after `embedding_alias`)."""
    if not text.strip():
        raise IngestionError("no text could be extracted from the document")
    plan = await asyncio.to_thread(chunker.plan, text, media_type=media_type)
    if not plan.chunks:
        raise IngestionError("document produced no chunks")
    lexical = await asyncio.to_thread(_analyze, analyzer, plan) if analyzer is not None else None
    try:
        vectors_out = await embed_in_batches(
            embeddings,
            [draft.text for draft in plan.chunks],
            batch_size=batch_size,
            concurrency=concurrency,
            breaker=breaker,
        )
    except ServiceError:  # includes CircuitOpenError and the malformed-response tollgate
        raise
    except Exception as exc:  # the same classification as the query path (its own log line)
        raise upstream_failure(exc, alias=embedding_alias, what="embedding call") from exc
    records = [
        ChunkRecord(
            tenant_id=tenant_id,
            doc_id=doc_id,
            chunk_id=f"{doc_id}#{index:05d}",
            text=draft.text,
            embedding=tuple(float(value) for value in vector),
            classification=classification,
            metadata={
                **base_metadata,
                **draft.metadata,
                "chunk_index": str(index),
                "embedding_model": embedding_model,
            },
            embedding_model=embedding_model,
            parent_id=draft.parent_id,
            department=department,
            region=region,
            tags=tags,
            **(lexical[index] if lexical is not None else {}),
        )
        for index, (draft, vector) in enumerate(zip(plan.chunks, vectors_out, strict=True))
    ]
    return records, list(plan.parents), chunker.version


async def index_document(
    *,
    settings: Settings,
    models: ModelProvider,
    vectors: VectorRepository,
    tenant_id: str,
    doc_id: str,
    text: str,
    source_name: str,
    classification: Classification,
    owner_user_id: str,
    metadata: Mapping[str, str],
    embedding_model: str,
    media_type: str = "text/plain",
    profile: LoadedProfile | None = None,
    breaker: CircuitBreaker | None = None,
    guard: DocumentGuard | None = None,
    chunk: Splitter = chunk_text,
    department: str | None = None,
    region: str | None = None,
    tags: frozenset[str] = frozenset(),
    job_id: str | None = None,
) -> int:
    """Chunk `text`, embed the chunks and replace the document; returns the chunk count.

    With a `profile` the document is chunked by the profile's chunker, ALWAYS carries lexical data
    (terms, identifiers, the analyzer version) whatever the retrieval settings say, and is stamped
    with the chunker version. Without one it is the legacy path: no lexical data, no stamps.
    `department`, `region` and `tags` are the document's attributes (every chunk carries them).
    With `job_id`, the same write completes that ingest job (see VectorRepository).
    Raises what `build_document_index` raises, and whatever `guard` raises. `chunk` is the
    recursive splitter (the ingestion service passes its own module's, so a test can observe it).
    """
    spec = settings.embedding_spec
    records, parents, chunker_version = await build_document_index(
        tenant_id=tenant_id,
        doc_id=doc_id,
        text=text,
        media_type=media_type,
        classification=classification,
        base_metadata={**metadata, "source_name": source_name},
        chunker=chunker_for(profile, settings, split=chunk),
        analyzer=ProfileAnalyzer.from_loaded(profile) if profile is not None else None,
        embeddings=build_embedder(models, spec),
        embedding_alias=spec.alias,
        embedding_model=embedding_model,
        batch_size=settings.embed_batch_size,
        concurrency=settings.embed_concurrency,
        breaker=breaker,
        department=department,
        region=region,
        tags=tags,
    )
    return await vectors.upsert_document(
        tenant_id,
        doc_id,
        records,
        owner_user_id=owner_user_id,
        source_name=source_name,
        guard=guard,
        parents=parents,
        chunker_version=chunker_version if profile is not None else None,
        job_id=job_id,
    )
