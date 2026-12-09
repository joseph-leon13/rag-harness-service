"""Batched embedding with bounded concurrency.

Each batch is one `aembed_documents` call under a semaphore. The async client means a cancelled
job cancels the HTTP request itself (no thread keeps calling the Gateway after shutdown), and the
concurrency bound is exactly the number of batches in flight.
"""

import asyncio
from collections.abc import Sequence

from langchain_core.embeddings import Embeddings

from rag_harness_service.core.exceptions import UpstreamModelError
from rag_harness_service.core.resilience import CircuitBreaker


async def embed_in_batches(
    embeddings: Embeddings,
    texts: Sequence[str],
    *,
    batch_size: int,
    concurrency: int,
    breaker: CircuitBreaker | None = None,
) -> list[list[float]]:
    if batch_size < 1 or concurrency < 1:
        raise ValueError("batch_size and concurrency must be >= 1")
    batches = [list(texts[i : i + batch_size]) for i in range(0, len(texts), batch_size)]
    semaphore = asyncio.Semaphore(concurrency)

    async def embed_batch(batch: list[str]) -> list[list[float]]:
        async with semaphore:
            if breaker is None:
                return await embeddings.aembed_documents(batch)
            return await breaker.call(lambda: embeddings.aembed_documents(batch))

    results = await asyncio.gather(*(embed_batch(batch) for batch in batches))
    vectors = [vector for batch_vectors in results for vector in batch_vectors]
    if len(vectors) != len(texts):
        raise ValueError(f"embedding count mismatch: {len(vectors)} vectors for {len(texts)} texts")
    for batch, batch_vectors in zip(batches, results, strict=True):
        if len(batch_vectors) != len(batch):
            raise ValueError("embedding batch size mismatch")
    # Each batch is validated on its own; one width ACROSS batches is what keeps a document from
    # storing vectors of different widths when no EMBEDDING_DIMENSIONS is configured.
    if len({len(vector) for vector in vectors}) > 1:
        raise UpstreamModelError(
            "embedding response is malformed: vectors differ in length across batches",
            details={"kind": "malformed"},
        )
    return vectors
