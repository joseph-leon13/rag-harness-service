"""The read-path chokepoint: every retrieval (graph node, retrieval-only eval) goes through here.

embed the query behind the breaker -> tenant + clearance scoped search -> redact chunk text.
"""

from rag_harness_service.core.exceptions import ServiceError, UpstreamModelError
from rag_harness_service.core.safety import redact_pii
from rag_harness_service.core.security.identity import Identity
from rag_harness_service.harness.context import HarnessDeps
from rag_harness_service.models.domain import RetrievedChunk


async def retrieve_chunks(
    deps: HarnessDeps, identity: Identity, question: str, *, top_k: int
) -> list[RetrievedChunk]:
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

    hits = await deps.vectors.search(
        identity.tenant_id,
        query_vector,
        allowed_classifications=identity.readable_classifications(),
        top_k=top_k,
    )
    chunks: list[RetrievedChunk] = []
    for hit in hits:
        chunk = hit.to_retrieved()
        chunk["text"] = redact_pii(chunk["text"]).text
        chunks.append(chunk)
    return chunks
