"""The embedding spec, its identity, and the only object the service embeds through.

`embedding_identity(spec)` is the ONE definition of what is stored as ChunkRecord.embedding_model
and compared at search: ingestion, retrieval and the stale-embedding log all call it. A change to
the alias, the dimensions or either prefix changes the identity, so a model or prompt swap shows
up as stale chunks instead of silently mixing vector spaces.

`build_embedder(models, spec)` returns the only embedder the service uses. It applies the prefixes
and validates every response, so a malformed upstream answer raises and nothing is stored. A
source scan keeps `models.embeddings(` inside this module.
"""

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.embeddings import Embeddings

from rag_harness_service.core.exceptions import UpstreamModelError
from rag_harness_service.gateway.errors import KIND_MALFORMED
from rag_harness_service.gateway.types import ModelProvider

# What the SDK raises when a 200 body is not an embedding list: `data` missing (KeyError, or a None
# that is then iterated: TypeError), a body that is not a JSON object (AttributeError), too few
# entries (IndexError). Transport and status failures are other classes and pass through untouched.
_SHAPE_ERRORS: tuple[type[Exception], ...] = (KeyError, TypeError, AttributeError, IndexError)


@dataclass(frozen=True, slots=True)
class EmbeddingSpec:
    alias: str
    dimensions: int | None = None
    query_prefix: str = ""  # e.g. Qwen3: "Instruct: <task>\nQuery:"
    document_prefix: str = ""  # e.g. e5: "passage: "


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def embedding_identity(spec: EmbeddingSpec) -> str:
    """`<alias>` plus `|doc=<sha>`, `|qry=<sha>` and `|dim=<n>` for each part that is set.

    The owner requires every spec field to move the identity. The query prefix never touches
    stored vectors, but it defines the space queries are compared in, so it is included: changing
    it marks existing chunks stale (re-ingest) rather than silently shifting search quality.
    """
    parts = [spec.alias]
    if spec.document_prefix:
        parts.append("doc=" + _digest(spec.document_prefix))
    if spec.query_prefix:
        parts.append("qry=" + _digest(spec.query_prefix))
    if spec.dimensions is not None:
        parts.append(f"dim={spec.dimensions}")
    return "|".join(parts)


def _malformed(reason: str, spec: EmbeddingSpec) -> UpstreamModelError:
    return UpstreamModelError(
        f"embedding response is malformed: {reason}",
        details={"alias": spec.alias, "kind": KIND_MALFORMED},
    )


def _validated(spec: EmbeddingSpec, raw: Any, expected: int) -> list[list[float]]:
    """The tollgate: count, non-empty finite float vectors, one length, the configured length."""
    if not isinstance(raw, list | tuple):
        raise _malformed("not a list of vectors", spec)
    if len(raw) != expected:
        raise _malformed(f"{len(raw)} vectors for {expected} inputs", spec)
    vectors: list[list[float]] = []
    for vector in raw:
        if not isinstance(vector, list | tuple) or not vector:
            raise _malformed("a vector is not a non-empty list", spec)
        try:
            for value in vector:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int | float)
                    or not math.isfinite(value)
                ):
                    raise _malformed("a vector holds a non-finite or non-numeric value", spec)
            vectors.append([float(value) for value in vector])
        except OverflowError:  # an integer too large for a float
            raise _malformed("a vector holds a number too large for a float", spec) from None
    if len({len(vector) for vector in vectors}) > 1:
        raise _malformed("vectors differ in length", spec)
    if spec.dimensions is not None and any(len(vector) != spec.dimensions for vector in vectors):
        raise _malformed(f"vector length differs from the configured {spec.dimensions}", spec)
    return vectors


class SpecEmbeddings(Embeddings):
    """Applies the spec's prefixes and validates every response from the wrapped embedder."""

    def __init__(self, inner: Embeddings, spec: EmbeddingSpec) -> None:
        self._inner = inner
        self._spec = spec

    @property
    def spec(self) -> EmbeddingSpec:
        return self._spec

    def _documents(self, texts: Sequence[str]) -> list[str]:
        return [self._spec.document_prefix + text for text in texts]

    def _query(self, text: str) -> str:
        return self._spec.query_prefix + text

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed = self._documents(texts)  # outside the try: a caller bug is not "malformed"
        try:
            raw = self._inner.embed_documents(prefixed)
        except _SHAPE_ERRORS as exc:  # the SDK reads the response body unguarded
            raise _malformed("the response has no data", self._spec) from exc
        return _validated(self._spec, raw, len(texts))

    def embed_query(self, text: str) -> list[float]:
        prefixed = self._query(text)  # outside the try: a caller bug is not "malformed"
        try:
            raw = self._inner.embed_query(prefixed)
        except _SHAPE_ERRORS as exc:
            raise _malformed("the response has no data", self._spec) from exc
        return _validated(self._spec, [raw], 1)[0]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed = self._documents(texts)  # outside the try: a caller bug is not "malformed"
        try:
            raw = await self._inner.aembed_documents(prefixed)
        except _SHAPE_ERRORS as exc:
            raise _malformed("the response has no data", self._spec) from exc
        return _validated(self._spec, raw, len(texts))

    async def aembed_query(self, text: str) -> list[float]:
        prefixed = self._query(text)  # outside the try: a caller bug is not "malformed"
        try:
            raw = await self._inner.aembed_query(prefixed)
        except _SHAPE_ERRORS as exc:
            raise _malformed("the response has no data", self._spec) from exc
        return _validated(self._spec, [raw], 1)[0]


def build_embedder(models: ModelProvider, spec: EmbeddingSpec) -> SpecEmbeddings:
    """The one place the service asks the provider for an embedding model."""
    if spec.dimensions is None:
        inner = models.embeddings(spec.alias)
    else:
        inner = models.embeddings(spec.alias, dimensions=spec.dimensions)
    return SpecEmbeddings(inner, spec)
