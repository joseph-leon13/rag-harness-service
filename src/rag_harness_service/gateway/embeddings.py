"""Embedding identity: the ONE definition of what is stored as ChunkRecord.embedding_model and
compared at search. Every call site resolves the identity through here, never through
`route.model_id`, so a change that alters the stored vectors changes the identity."""

import hashlib

from rag_harness_service.gateway.types import ModelRoute


def embedding_identity(route: ModelRoute) -> str:
    """Changes iff the STORED vectors would change: the model id, the document prefix and the
    output dimension. The query prefix is deliberately excluded (it never touches stored vectors).
    Identical to `route.model_id` when neither a document prefix nor a dimension is set, so
    existing data stays valid."""
    parts = [route.model_id]
    if route.document_prefix:
        parts.append("doc=" + hashlib.sha256(route.document_prefix.encode()).hexdigest()[:12])
    if route.dimensions is not None:
        parts.append(f"dim={route.dimensions}")
    return "|".join(parts)
