"""A persistent embedding cache for benchmark runs (stdlib sqlite3, one file).

It makes a run repeatable despite batch non-invariance of the embedding server, and lets a memory
backend re-index a large corpus without paying for the embeddings again.

The cache sits BELOW the service's embedder: `CachingModelProvider.embeddings(alias)` returns an
`Embeddings` that `build_embedder` wraps, so prefixes are already applied to the text it sees and
every response is still validated by the service's tollgate.

Key: sha256(embedding_identity \\0 served_model_name \\0 kind \\0 text), kind = doc | query.
`served_model_name` is what the Gateway reported (x-litellm-model-name) on ONE probe call at run
start, so repointing an alias at another model changes every key and old vectors are never reused.
If the probe cannot name exactly one model the cache refuses to be used. Values are float64 bytes
exactly as the model returned them.
"""

import hashlib
import math
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from rag_harness_service.gateway.preflight import GatewayReport
from rag_harness_service.gateway.served_models import ServedModelRecord
from rag_harness_service.gateway.types import ModelProvider

CACHE_FILE: Final = "embeddings.sqlite"
PROBE_TEXT: Final = "rag-eval served-model probe"
_SCHEMA: Final = (
    "CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, dim INTEGER NOT NULL, "
    "vector BLOB NOT NULL) WITHOUT ROWID"
)


class EmbeddingCacheError(ValueError):
    """The cache cannot be used safely (the served model is unknown, or the file is corrupt)."""


def cache_key(identity: str, served_model_name: str, kind: str, text: str) -> str:
    if kind not in ("doc", "query"):
        raise ValueError("kind must be 'doc' or 'query'")
    joined = "\0".join((identity, served_model_name, kind, text))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _unusable(error: sqlite3.OperationalError) -> EmbeddingCacheError:
    return EmbeddingCacheError(
        f"the embedding cache is unusable ({error}); another rag-eval run may be using it: "
        "wait for it, or pass --no-embedding-cache or another --cache-dir"
    )


def is_valid_vector(vector: object, dimensions: int | None) -> bool:
    """A non-empty list of finite real numbers (no bool, no str), of the expected length when it
    is known. Only such vectors are stored; anything else goes back to the caller untouched so
    the service's own tollgate refuses it."""
    if not isinstance(vector, list | tuple) or not vector:
        return False
    if dimensions is not None and len(vector) != dimensions:
        return False
    try:
        return all(
            not isinstance(value, bool) and isinstance(value, int | float) and math.isfinite(value)
            for value in vector
        )
    except OverflowError:  # an integer too large for a float
        return False


class EmbeddingStore:
    """The sqlite file. One connection, used from the thread that opened it: the runner embeds
    through the async methods on the event loop thread, and sqlite3 refuses any other thread
    loudly rather than racing."""

    def __init__(self, directory: Path, *, timeout: float = 30.0) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        try:
            self._db = sqlite3.connect(directory / CACHE_FILE, timeout=timeout)
            with self._db:
                self._db.execute(_SCHEMA)
        except sqlite3.OperationalError as error:
            raise _unusable(error) from None

    def get_many(self, keys: Sequence[str]) -> dict[str, list[float]]:
        found: dict[str, list[float]] = {}
        for key in keys:
            try:
                row = self._db.execute(
                    "SELECT dim, vector FROM embeddings WHERE key = ?", (key,)
                ).fetchone()
            except sqlite3.OperationalError as error:
                raise _unusable(error) from None
            if row is None:
                continue
            dim, blob = row
            vector = np.frombuffer(blob, dtype="<f8")
            if vector.shape[0] != dim:
                raise EmbeddingCacheError("the embedding cache holds a corrupt row")
            found[key] = vector.tolist()
        return found

    def put_many(self, items: Mapping[str, Sequence[float]]) -> None:
        rows = [
            (key, len(vector), np.asarray(vector, dtype="<f8").tobytes())
            for key, vector in items.items()
        ]
        try:
            with self._db:
                self._db.executemany(
                    "INSERT OR REPLACE INTO embeddings (key, dim, vector) VALUES (?, ?, ?)", rows
                )
        except sqlite3.OperationalError as error:
            raise _unusable(error) from None

    def count(self) -> int:
        return int(self._db.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0])

    def close(self) -> None:
        self._db.close()


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0


class CachingEmbeddings(Embeddings):
    def __init__(
        self,
        inner: Embeddings,
        store: EmbeddingStore,
        identity: str,
        served: str,
        stats: CacheStats,
        dimensions: int | None = None,
    ) -> None:
        self._dimensions = dimensions
        self._inner = inner
        self._store = store
        self._identity = identity
        self._served = served
        self._stats = stats

    def _key(self, kind: str, text: str) -> str:
        return cache_key(self._identity, self._served, kind, text)

    def _lookup(self, kind: str, texts: Sequence[str]) -> tuple[list[str], dict[str, list[float]]]:
        keys = [self._key(kind, text) for text in texts]
        found = self._store.get_many(list(dict.fromkeys(keys)))
        return keys, found

    def _remember(
        self,
        keys: Sequence[str],
        texts: Sequence[str],
        found: dict[str, list[float]],
        fresh: Sequence[Sequence[float]],
        missing: Sequence[int],
    ) -> list[list[float]]:
        if len(fresh) != len(missing):
            raise EmbeddingCacheError("the embedding call returned the wrong number of vectors")
        stored: dict[str, list[float]] = {}
        unvalidated: dict[str, Sequence[float]] = {}
        for i, vector in zip(missing, fresh, strict=True):
            if is_valid_vector(vector, self._dimensions):
                stored[keys[i]] = [float(value) for value in vector]
            else:
                unvalidated[keys[i]] = vector  # never stored; the service's tollgate refuses it
        self._store.put_many(stored)
        results = {**unvalidated, **found, **stored}
        self._stats.hits += len(texts) - len(missing)
        self._stats.misses += len(missing)
        return [results[key] for key in keys]  # type: ignore[misc]

    @staticmethod
    def _missing(keys: Sequence[str], found: dict[str, list[float]]) -> list[int]:
        seen: set[str] = set()
        missing: list[int] = []
        for index, key in enumerate(keys):
            if key not in found and key not in seen:
                seen.add(key)
                missing.append(index)
        return missing

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        keys, found = self._lookup("doc", texts)
        missing = self._missing(keys, found)
        fresh = self._inner.embed_documents([texts[i] for i in missing]) if missing else []
        return self._remember(keys, texts, found, fresh, missing)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        keys, found = self._lookup("doc", texts)
        missing = self._missing(keys, found)
        fresh = await self._inner.aembed_documents([texts[i] for i in missing]) if missing else []
        return self._remember(keys, texts, found, fresh, missing)

    def embed_query(self, text: str) -> list[float]:
        keys, found = self._lookup("query", [text])
        missing = self._missing(keys, found)
        fresh = [self._inner.embed_query(text)] if missing else []
        return self._remember(keys, [text], found, fresh, missing)[0]

    async def aembed_query(self, text: str) -> list[float]:
        keys, found = self._lookup("query", [text])
        missing = self._missing(keys, found)
        fresh = [await self._inner.aembed_query(text)] if missing else []
        return self._remember(keys, [text], found, fresh, missing)[0]


async def probe_served_model(inner: ModelProvider, record: ServedModelRecord, alias: str) -> str:
    """Embed one probe text through `inner` and read the model that answered from `record` (the
    run's open record, which therefore also holds this response). Refuses unless exactly one
    model served `alias` and every response named its model."""
    await inner.embeddings(alias).aembed_query(PROBE_TEXT)
    models = {m.model_name for m in record.models() if m.alias == alias}
    if record.unattributed or len(models) != 1:
        raise EmbeddingCacheError(
            f"the probe could not name the model behind alias {alias!r} (the Gateway must "
            "send x-litellm-model-group, -id and -name); refusing to index or reuse vectors"
        )
    return next(iter(models))


class CachingModelProvider:
    """A `ModelProvider` whose embeddings are cached. Nothing else changes: chat, verify and close
    pass straight through. Call `use_served_model` with the probed name before asking for
    embeddings; until then it refuses."""

    def __init__(self, inner: ModelProvider, store: EmbeddingStore, identity: str) -> None:
        self._inner = inner
        self._store = store
        self._identity = identity
        self._served: str | None = None
        self.stats = CacheStats()

    @property
    def served_model_name(self) -> str | None:
        return self._served

    def use_served_model(self, name: str) -> None:
        """Set the model name (from `probe_served_model`) the cache keys on."""
        self._served = name

    def chat(self, alias: str, *, temperature: float = 0.0) -> BaseChatModel:
        return self._inner.chat(alias, temperature=temperature)

    def embeddings(self, alias: str, *, dimensions: int | None = None) -> Embeddings:
        if self._served is None:
            raise EmbeddingCacheError(
                "the served model is not known yet; call use_served_model first"
            )
        inner = (
            self._inner.embeddings(alias)
            if dimensions is None
            else self._inner.embeddings(alias, dimensions=dimensions)
        )
        return CachingEmbeddings(
            inner, self._store, self._identity, self._served, self.stats, dimensions
        )

    async def verify(self, required_aliases: Mapping[str, str]) -> GatewayReport:
        return await self._inner.verify(required_aliases)

    async def aclose(self) -> None:
        await self._inner.aclose()
