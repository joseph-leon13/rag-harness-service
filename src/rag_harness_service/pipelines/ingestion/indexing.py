"""The ONE indexing path: text -> chunks -> embeddings -> an atomic document upsert.

The ingestion service (after it has parsed an upload) and the eval runner (which already holds
text) both index through `index_document`, so a benchmark measures exactly the chunks, metadata
and embedding identity the service would have stored. There is no second copy of this logic.
"""

import asyncio
from collections.abc import Callable, Mapping

from rag_harness_service.core.config import Settings
from rag_harness_service.core.exceptions import IngestionError, ServiceError
from rag_harness_service.core.resilience import CircuitBreaker
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.gateway.embeddings import build_embedder
from rag_harness_service.gateway.errors import upstream_failure
from rag_harness_service.gateway.types import ModelProvider
from rag_harness_service.models.domain import ChunkRecord
from rag_harness_service.pipelines.ingestion.chunking import chunk_text
from rag_harness_service.pipelines.ingestion.embedding import embed_in_batches
from rag_harness_service.repositories.base import DocumentGuard, VectorRepository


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
    breaker: CircuitBreaker | None = None,
    guard: DocumentGuard | None = None,
    chunk: Callable[..., list[str]] = chunk_text,
) -> int:
    """Chunk `text`, embed the chunks and replace the document; returns the chunk count.

    Raises IngestionError for blank text or no chunks, a ServiceError for a failed embedding call
    (an unclassified failure becomes an UpstreamModelError), and whatever `guard` raises. `chunk`
    is the chunker (the ingestion service passes its own module's, so a test can observe it).
    """
    if not text.strip():
        raise IngestionError("no text could be extracted from the document")
    texts = await asyncio.to_thread(
        chunk,
        text,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    if not texts:
        raise IngestionError("document produced no chunks")
    spec = settings.embedding_spec
    try:
        vectors_out = await embed_in_batches(
            build_embedder(models, spec),
            texts,
            batch_size=settings.embed_batch_size,
            concurrency=settings.embed_concurrency,
            breaker=breaker,
        )
    except ServiceError:  # includes CircuitOpenError and the malformed-response tollgate
        raise
    except Exception as exc:  # the same classification as the query path (its own log line)
        raise upstream_failure(exc, alias=spec.alias, what="embedding call") from exc
    records = [
        ChunkRecord(
            tenant_id=tenant_id,
            doc_id=doc_id,
            chunk_id=f"{doc_id}#{index:05d}",
            text=chunk_body,
            embedding=tuple(float(value) for value in vector),
            classification=classification,
            metadata={
                **metadata,
                "source_name": source_name,
                "chunk_index": str(index),
                "embedding_model": embedding_model,
            },
            embedding_model=embedding_model,
        )
        for index, (chunk_body, vector) in enumerate(zip(texts, vectors_out, strict=True))
    ]
    return await vectors.upsert_document(
        tenant_id,
        doc_id,
        records,
        owner_user_id=owner_user_id,
        source_name=source_name,
        guard=guard,
    )
