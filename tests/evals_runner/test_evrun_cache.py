"""The embedding cache: keyed by the model that actually served, refused when it cannot tell."""

import hashlib
import sqlite3

import pytest

from rag_harness_service.evals.embedding_cache import (
    CACHE_FILE,
    CachingModelProvider,
    EmbeddingCacheError,
    EmbeddingStore,
    cache_key,
    probe_served_model,
)
from rag_harness_service.gateway.served_models import (
    MODEL_GROUP_HEADER,
    MODEL_ID_HEADER,
    MODEL_NAME_HEADER,
    record_served_models,
)
from tests.evalfakes import FAKE_HEADERS, served_provider
from tests.fakes import FakeModelProvider, HashingEmbeddings

IDENTITY = "embed|dim=256"


def renamed(name: str) -> dict[str, str]:
    return {**FAKE_HEADERS, MODEL_NAME_HEADER: name}


def test_the_key_is_the_documented_digest():
    expected = hashlib.sha256(b"embed|dim=256\0fake/m\0doc\0hello").hexdigest()

    assert cache_key("embed|dim=256", "fake/m", "doc", "hello") == expected
    assert cache_key("embed|dim=256", "fake/m", "query", "hello") != expected
    assert cache_key("embed|dim=256", "fake/other", "doc", "hello") != expected
    with pytest.raises(ValueError, match="kind"):
        cache_key("i", "m", "passage", "t")


async def test_a_second_run_reads_the_vectors_back_without_calling_the_model(tmp_path):
    provider, inner = served_provider()
    store = EmbeddingStore(tmp_path)
    cached = CachingModelProvider(provider, store, IDENTITY)
    with record_served_models() as record:
        cached.use_served_model(await probe_served_model(provider, record, "embed"))
    embedder = cached.embeddings("embed")

    first = await embedder.aembed_documents(["red fox", "blue whale"])
    again = await embedder.aembed_documents(["blue whale", "red fox"])

    assert again == [first[1], first[0]]
    assert inner.documents == ["red fox", "blue whale"]  # the second call never reached it
    assert (cached.stats.hits, cached.stats.misses) == (2, 2)
    query = await embedder.aembed_query("red fox")
    assert (await embedder.aembed_query("red fox")) == query
    assert inner.queries == ["rag-eval served-model probe", "red fox"]  # the repeat was a hit
    store.close()


async def test_values_are_float64_bytes_exactly_as_returned(tmp_path):
    store = EmbeddingStore(tmp_path)
    vector = [0.1, 1 / 3, -2.5e-300, 1e300]

    store.put_many({"k": vector})

    assert store.get_many(["k", "missing"]) == {"k": vector}
    row = sqlite3.connect(tmp_path / CACHE_FILE).execute("SELECT dim, vector FROM embeddings")
    dim, blob = row.fetchone()
    assert dim == 4 and len(blob) == 32
    store.close()


async def test_repointing_the_alias_changes_every_key_so_old_vectors_are_not_reused(tmp_path):
    store = EmbeddingStore(tmp_path)
    for name in ("fake/model-a", "fake/model-b"):
        provider, inner = served_provider(renamed(name))
        cached = CachingModelProvider(provider, store, IDENTITY)
        with record_served_models() as record:
            probed = await probe_served_model(provider, record, "embed")
            assert probed == name
            cached.use_served_model(probed)
        await cached.embeddings("embed").aembed_documents(["same text"])
        assert inner.documents == ["same text"]  # embedded again under the new model name
    assert store.count() == 2
    store.close()


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {MODEL_GROUP_HEADER: "embed"},
        {MODEL_GROUP_HEADER: "embed", MODEL_ID_HEADER: "id", MODEL_NAME_HEADER: "has space"},
    ],
)
async def test_a_probe_that_cannot_name_the_model_refuses_the_cache(tmp_path, headers):
    provider, _ = served_provider(headers)
    store = EmbeddingStore(tmp_path)
    cached = CachingModelProvider(provider, store, IDENTITY)

    with record_served_models() as record, pytest.raises(EmbeddingCacheError, match="probe"):
        await probe_served_model(provider, record, "embed")

    with pytest.raises(EmbeddingCacheError, match="use_served_model"):
        cached.embeddings("embed")
    store.close()


async def test_a_corrupt_row_is_refused(tmp_path):
    store = EmbeddingStore(tmp_path)
    store.put_many({"k": [1.0, 2.0]})
    connection = sqlite3.connect(tmp_path / CACHE_FILE)
    connection.execute("UPDATE embeddings SET dim = 3")
    connection.commit()
    connection.close()

    with pytest.raises(EmbeddingCacheError, match="corrupt"):
        store.get_many(["k"])
    store.close()


async def test_chat_verify_and_close_pass_through(tmp_path):
    provider, _ = served_provider()
    store = EmbeddingStore(tmp_path)
    cached = CachingModelProvider(provider, store, IDENTITY)

    await cached.verify({"EMBEDDING_ALIAS": "embed"})
    cached.chat("fast")
    await cached.aclose()

    assert provider.verified == [{"EMBEDDING_ALIAS": "embed"}]
    assert provider.requested == [("fast", 0.0)] and provider.closed
    store.close()


class ScriptedEmbeddings(HashingEmbeddings):
    def __init__(self, vectors):
        super().__init__()
        self.vectors = vectors

    async def aembed_documents(self, texts):
        return self.vectors[: len(texts)]


@pytest.mark.parametrize(
    "vector",
    [[True, False], ["a", "b"], [1.0, float("nan")], [1.0, float("inf")], [], [1.0], [None, 1.0]],
)
async def test_an_invalid_vector_is_returned_untouched_and_never_stored(tmp_path, vector):
    store = EmbeddingStore(tmp_path)
    cached = CachingModelProvider(
        FakeModelProvider(embeddings=ScriptedEmbeddings([vector])), store, IDENTITY
    )
    cached.use_served_model("fake/m")

    result = await cached.embeddings("embed", dimensions=2).aembed_documents(["t"])

    assert result == [vector] or str(result) == str([vector])  # raw: the tollgate refuses it
    assert store.count() == 0
    store.close()


async def test_a_valid_vector_is_stored_as_floats_and_a_bad_sibling_is_not(tmp_path):
    store = EmbeddingStore(tmp_path)
    inner = ScriptedEmbeddings([[1, 2.5], [True, 1.0]])
    cached = CachingModelProvider(FakeModelProvider(embeddings=inner), store, IDENTITY)
    cached.use_served_model("fake/m")

    await cached.embeddings("embed", dimensions=2).aembed_documents(["good", "bad"])

    assert store.count() == 1
    assert list(store.get_many([cache_key(IDENTITY, "fake/m", "doc", "good")]).values()) == [
        [1.0, 2.5]
    ]
    store.close()


def test_a_locked_cache_is_reported_as_unusable_not_as_a_sqlite_traceback(tmp_path):
    store = EmbeddingStore(tmp_path, timeout=0.05)
    store.put_many({"k": [1.0]})
    other = sqlite3.connect(tmp_path / CACHE_FILE)
    other.execute("BEGIN EXCLUSIVE")
    try:
        with pytest.raises(EmbeddingCacheError, match="another rag-eval run"):
            store.get_many(["k"])
        with pytest.raises(EmbeddingCacheError, match="unusable"):
            store.put_many({"j": [2.0]})
        with pytest.raises(EmbeddingCacheError, match="unusable"):
            EmbeddingStore(tmp_path, timeout=0.05)  # opening a locked cache is refused too
    finally:
        other.rollback()
        other.close()
        store.close()
