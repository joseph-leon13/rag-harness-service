"""The read-path chokepoint: every retrieval (graph node, retrieval-only eval) goes through here.

embed the query behind the breaker -> tenant + clearance scoped search -> redact chunk text.
"""

from dataclasses import dataclass

from rag_harness_service.core.exceptions import ServiceError, UpstreamModelError
from rag_harness_service.core.safety import redact_pii
from rag_harness_service.core.security.identity import Identity
from rag_harness_service.gateway.embeddings import embedding_identity
from rag_harness_service.gateway.types import ModelKind
from rag_harness_service.harness.context import HarnessDeps
from rag_harness_service.models.domain import RetrievedChunk


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    chunks: list[RetrievedChunk]
    # Chunks in READABLE documents embedded with another model or dimension (invisible to
    # search). Only counted when the search came back empty; otherwise 0.
    stale_embedding_chunks: int = 0


async def retrieve_with_diagnostics(
    deps: HarnessDeps, identity: Identity, question: str, *, top_k: int
) -> RetrievalResult:
    alias = deps.settings.embedding_alias
    embeddings = deps.models.embeddings(alias)
    breaker = deps.breakers.get(f"embed:{alias}")
    try:
        query_vector = await breaker.call(lambda: embeddings.aembed_query(question))
    except ServiceError:  # includes CircuitOpenError: never relabel it as an upstream failure
        raise
    except Exception as exc:
        raise UpstreamModelError(
            f"embedding call failed: {type(exc).__name__}", details={"alias": alias}
        ) from exc

    embedding_model = embedding_identity(deps.models.resolve(alias, ModelKind.EMBEDDING))
    allowed = identity.readable_classifications()
    hits = await deps.vectors.search(
        identity.tenant_id,
        query_vector,
        embedding_model=embedding_model,
        allowed_classifications=allowed,
        top_k=top_k,
    )
    chunks: list[RetrievedChunk] = []
    for hit in hits:
        chunk = hit.to_retrieved()
        chunk["text"] = redact_pii(chunk["text"]).text
        chunks.append(chunk)
    stale = 0
    if not chunks:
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
