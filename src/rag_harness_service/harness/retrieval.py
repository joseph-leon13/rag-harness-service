"""The read-path chokepoint: every retrieval (graph node, retrieval-only eval) goes through here.

embed the query behind the breaker -> tenant + clearance scoped search -> redact chunk text.
"""

import time
from dataclasses import dataclass

from rag_harness_service.core.exceptions import ServiceError
from rag_harness_service.core.observability import telemetry_span
from rag_harness_service.core.safety import redact_pii
from rag_harness_service.core.security.identity import Identity
from rag_harness_service.core.telemetry import record_retrieval_duration
from rag_harness_service.gateway.embeddings import build_embedder, embedding_identity
from rag_harness_service.gateway.errors import upstream_failure
from rag_harness_service.harness.context import HarnessDeps
from rag_harness_service.models.domain import RetrievedChunk


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    chunks: list[RetrievedChunk]
    # Chunks in READABLE documents embedded with another model or dimension (invisible to
    # search). Always counted, over exactly the documents the search may read, so a partly stale
    # tenant is flagged even when other hits came back, and nothing hidden is revealed.
    stale_embedding_chunks: int = 0


async def retrieve_with_diagnostics(
    deps: HarnessDeps, identity: Identity, question: str, *, top_k: int
) -> RetrievalResult:
    started = time.perf_counter()
    outcome = "error"
    try:
        with telemetry_span("rag.retrieve", top_k=top_k) as span:
            result = await _retrieve(deps, identity, question, top_k=top_k)
            span["chunks"] = len(result.chunks)
            span["stale_chunks"] = result.stale_embedding_chunks
            outcome = "ok" if result.chunks else "insufficient"
            return result
    finally:
        record_retrieval_duration((time.perf_counter() - started) * 1000, outcome)


async def _retrieve(
    deps: HarnessDeps, identity: Identity, question: str, *, top_k: int
) -> RetrievalResult:
    spec = deps.settings.embedding_spec
    alias = spec.alias
    embeddings = build_embedder(deps.models, spec)
    breaker = deps.breakers.get(f"embed:{alias}")
    try:
        query_vector = await breaker.call(lambda: embeddings.aembed_query(question))
    except ServiceError:  # includes CircuitOpenError: never relabel it as an upstream failure
        raise
    except Exception as exc:
        raise upstream_failure(exc, alias=alias, what="embedding call") from exc

    embedding_model = embedding_identity(spec)
    allowed = identity.readable_classifications()
    hits = await deps.vectors.search(
        identity.tenant_id,
        query_vector,
        embedding_model=embedding_model,
        allowed_classifications=allowed,
        top_k=top_k,
    )
    chunks: list[RetrievedChunk] = []
    with telemetry_span("rag.redact", chunks=len(hits)) as span:
        redactions = 0
        for hit in hits:
            chunk = hit.to_retrieved()
            redacted = redact_pii(chunk["text"])
            redactions += sum(redacted.counts.values())
            chunk["text"] = redacted.text
            chunks.append(chunk)
        span["redactions"] = redactions
    # Never conditional on the hits: the call, and its cost, must not depend on what exists.
    stale = await deps.vectors.count_stale_embeddings(
        identity.tenant_id,
        embedding_model=embedding_model,
        embedding_dim=len(query_vector),
        allowed_classifications=allowed,
    )
    return RetrievalResult(chunks=chunks, stale_embedding_chunks=stale)


async def retrieve_chunks(
    deps: HarnessDeps, identity: Identity, question: str, *, top_k: int
) -> list[RetrievedChunk]:
    return (await retrieve_with_diagnostics(deps, identity, question, top_k=top_k)).chunks
