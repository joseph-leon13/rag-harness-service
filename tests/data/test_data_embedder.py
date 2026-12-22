"""build_embedder / SpecEmbeddings: prefixes exactly where specified, `dimensions` only when set,
and a tollgate on every response (a malformed vector raises and nothing is stored)."""

import math
import threading

import pytest
from langchain_core.embeddings import Embeddings

from rag_harness_service.core.exceptions import UpstreamModelError
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.gateway.embeddings import EmbeddingSpec, build_embedder
from rag_harness_service.models.domain import JobStatus
from rag_harness_service.repositories.memory import (
    InMemoryBlobStore,
    InMemoryJobRepository,
    InMemoryVectorRepository,
)
from rag_harness_service.services.ingestion import IngestionService
from tests.authzhelpers import default_engine
from tests.fakes import FakeModelProvider, HashingEmbeddings, make_settings

ALICE = Identity("tenant-a", "alice", Classification.INTERNAL)
GOOD = [0.1, 0.2, 0.3]
UNSET = object()


class ScriptedEmbeddings(Embeddings):
    """Records the exact texts it receives and answers with scripted raw values."""

    def __init__(self, documents=UNSET, query=UNSET, raises: Exception | None = None) -> None:
        self.documents = documents
        self.query = query
        self.raises = raises
        self.document_texts: list[list[str]] = []
        self.query_texts: list[str] = []

    def embed_documents(self, texts):
        self.document_texts.append(list(texts))
        if self.raises:
            raise self.raises
        return [GOOD for _ in texts] if self.documents is UNSET else self.documents

    def embed_query(self, text):
        self.query_texts.append(text)
        if self.raises:
            raise self.raises
        return GOOD if self.query is UNSET else self.query


def make(inner: Embeddings, **spec_fields):
    provider = FakeModelProvider(embeddings=inner)
    spec = EmbeddingSpec(alias="embed", **spec_fields)
    return build_embedder(provider, spec), provider


# ---------------------------------------------------------------- prefixes and dimensions


async def test_prefixes_appear_exactly_where_specified():
    inner = ScriptedEmbeddings()
    embedder, _ = make(inner, query_prefix="Q: ", document_prefix="D: ")

    embedder.embed_documents(["a", "b"])
    await embedder.aembed_documents(["c"])
    embedder.embed_query("what")
    await embedder.aembed_query("when")

    assert inner.document_texts == [["D: a", "D: b"], ["D: c"]]
    assert inner.query_texts == ["Q: what", "Q: when"]


async def test_no_prefix_is_added_when_none_is_set():
    inner = ScriptedEmbeddings()
    embedder, _ = make(inner)

    embedder.embed_documents(["a"])
    await embedder.aembed_query("when")

    assert inner.document_texts == [["a"]] and inner.query_texts == ["when"]


async def test_each_prefix_touches_only_its_own_side():
    inner = ScriptedEmbeddings()
    embedder, _ = make(inner, query_prefix="Q: ")

    embedder.embed_documents(["a"])
    embedder.embed_query("b")
    assert inner.document_texts == [["a"]] and inner.query_texts == ["Q: b"]

    inner2 = ScriptedEmbeddings()
    embedder2, _ = make(inner2, document_prefix="D: ")
    embedder2.embed_documents(["a"])
    embedder2.embed_query("b")
    assert inner2.document_texts == [["D: a"]] and inner2.query_texts == ["b"]


def test_dimensions_are_requested_only_when_set():
    _, unset = make(ScriptedEmbeddings())
    _, set_to = make(ScriptedEmbeddings(documents=[[0.0] * 512]), dimensions=512)

    assert unset.embedding_dimensions == [None]
    assert set_to.embedding_dimensions == [512]


def test_an_unset_dimension_is_never_passed_to_the_provider_at_all():
    class NoDimensionsProvider:
        def embeddings(self, alias):  # a provider without the keyword: passing it raises
            return ScriptedEmbeddings()

    embedder = build_embedder(NoDimensionsProvider(), EmbeddingSpec(alias="embed"))

    assert embedder.embed_query("q") == GOOD


def test_the_alias_requested_from_the_provider_is_the_spec_alias():
    provider = FakeModelProvider(embeddings=ScriptedEmbeddings())

    build_embedder(provider, EmbeddingSpec(alias="embed-x"))

    assert provider.requested == [("embed-x", None)]


def test_valid_vectors_pass_through_as_floats():
    embedder, _ = make(ScriptedEmbeddings(documents=[[1, 2], [3.5, 4]], query=[1, 2]))

    assert embedder.embed_documents(["a", "b"]) == [[1.0, 2.0], [3.5, 4.0]]
    assert embedder.embed_query("q") == [1.0, 2.0]


def test_an_empty_batch_is_valid():
    embedder, _ = make(ScriptedEmbeddings(documents=[]))

    assert embedder.embed_documents([]) == []


# ---------------------------------------------------------------- U6: malformed responses

BAD_BATCHES = {
    "fewer vectors than inputs": [GOOD],
    "more vectors than inputs": [GOOD, GOOD, GOOD],
    "wrong length for the configured dimensions": [[0.1, 0.2], [0.1, 0.2]],
    "nan": [GOOD, [0.1, math.nan, 0.3]],
    "positive infinity": [[math.inf, 0.2, 0.3], GOOD],
    "negative infinity": [GOOD, [0.1, -math.inf, 0.3]],
    "base64 string where floats are expected": ["AAECAwQF", "AAECAwQF"],
    "base64 string inside a vector": [GOOD, ["AAEC", "AwQF", "BgcI"]],
    "empty vector": [[], []],
    "ragged lengths": [GOOD, [0.1, 0.2, 0.3, 0.4]],
    "a bool in a vector": [GOOD, [True, 0.2, 0.3]],
    "a None in a vector": [GOOD, [None, 0.2, 0.3]],
    "a nested list": [GOOD, [[0.1], 0.2, 0.3]],
    "data missing (None)": None,
    "a bare string": "AAECAwQF",
    "a dict": {"data": []},
}


@pytest.mark.parametrize("name", sorted(BAD_BATCHES))
async def test_a_malformed_batch_raises_a_typed_error_sync_and_async(name):
    raw = BAD_BATCHES[name]
    embedder, _ = make(ScriptedEmbeddings(documents=raw), dimensions=3)

    with pytest.raises(UpstreamModelError) as sync_error:
        embedder.embed_documents(["a", "b"])
    with pytest.raises(UpstreamModelError):
        await embedder.aembed_documents(["a", "b"])

    assert sync_error.value.details["kind"] == "malformed"
    assert sync_error.value.details["alias"] == "embed"


BAD_QUERIES = {
    "wrong length": [0.1, 0.2],
    "nan": [0.1, math.nan, 0.3],
    "infinity": [0.1, math.inf, 0.3],
    "base64 string": "AAECAwQF",
    "empty": [],
    "a vector of vectors": [GOOD],
    "None": None,
}


@pytest.mark.parametrize("name", sorted(BAD_QUERIES))
async def test_a_malformed_query_vector_raises(name):
    embedder, _ = make(ScriptedEmbeddings(query=BAD_QUERIES[name]), dimensions=3)

    with pytest.raises(UpstreamModelError):
        embedder.embed_query("q")
    with pytest.raises(UpstreamModelError):
        await embedder.aembed_query("q")


async def test_a_response_without_a_data_key_is_malformed_not_a_keyerror():
    embedder, _ = make(ScriptedEmbeddings(raises=KeyError("data")))

    with pytest.raises(UpstreamModelError) as error:
        embedder.embed_documents(["a"])
    with pytest.raises(UpstreamModelError):
        embedder.embed_query("q")
    with pytest.raises(UpstreamModelError):
        await embedder.aembed_documents(["a"])
    with pytest.raises(UpstreamModelError):
        await embedder.aembed_query("q")

    assert error.value.details["kind"] == "malformed"


async def test_other_errors_from_the_provider_are_not_relabelled():
    embedder, _ = make(ScriptedEmbeddings(raises=ConnectionError("down")))

    with pytest.raises(ConnectionError):
        embedder.embed_documents(["a"])
    with pytest.raises(ConnectionError):
        await embedder.aembed_query("q")


def test_without_configured_dimensions_the_first_length_is_accepted_if_consistent():
    embedder, _ = make(ScriptedEmbeddings(documents=[[0.1, 0.2], [0.3, 0.4]]))

    assert embedder.embed_documents(["a", "b"]) == [[0.1, 0.2], [0.3, 0.4]]


UNSET_DIMENSION_BAD_BATCHES = {
    "ragged lengths": [GOOD, [0.1, 0.2, 0.3, 0.4]],
    "empty vector": [[], []],
    "one empty vector": [GOOD, []],
}


@pytest.mark.parametrize("name", sorted(UNSET_DIMENSION_BAD_BATCHES))
async def test_a_malformed_batch_raises_with_dimensions_unset_too(name):
    embedder, _ = make(ScriptedEmbeddings(documents=UNSET_DIMENSION_BAD_BATCHES[name]))

    with pytest.raises(UpstreamModelError):
        embedder.embed_documents(["a", "b"])
    with pytest.raises(UpstreamModelError):
        await embedder.aembed_documents(["a", "b"])


async def test_an_empty_query_vector_raises_with_dimensions_unset():
    embedder, _ = make(ScriptedEmbeddings(query=[]))

    with pytest.raises(UpstreamModelError):
        embedder.embed_query("q")
    with pytest.raises(UpstreamModelError):
        await embedder.aembed_query("q")


async def test_an_integer_too_large_for_a_float_is_malformed_not_an_overflow_error():
    huge = 10**400
    embedder, _ = make(ScriptedEmbeddings(documents=[[huge, 1]], query=[1, huge]))

    with pytest.raises(UpstreamModelError) as error:
        embedder.embed_documents(["a"])
    with pytest.raises(UpstreamModelError):
        await embedder.aembed_query("q")

    assert error.value.details["kind"] == "malformed"


# ---------------------------------------------------------------- nothing is stored


def ingestion(embeddings: Embeddings, **settings):
    jobs = InMemoryJobRepository()
    vectors = InMemoryVectorRepository(jobs=jobs)
    service = IngestionService(
        policy=default_engine(),
        settings=make_settings(chunk_size=100, chunk_overlap=10, embed_batch_size=2, **settings),
        vectors=vectors,
        jobs=jobs,
        blobs=InMemoryBlobStore(),
        models=FakeModelProvider(embeddings=embeddings),
        breakers=_Breakers(),
    )
    return service, vectors


class _Breaker:
    def seconds_until_probe(self) -> float:
        return 0.0

    async def call(self, fn):
        return await fn()


class _Breakers:
    def get(self, name):
        return _Breaker()


TEXT = b"The quick brown fox jumps over the lazy dog. " * 12


class OneBadBatch(HashingEmbeddings):
    """Every batch is fine except the second one, which comes back malformed."""

    def __init__(self, dim: int, bad) -> None:
        super().__init__(dim)
        self.bad = bad
        self.batches = 0
        self._lock = threading.Lock()

    def embed_documents(self, texts):
        with self._lock:
            self.batches += 1
            number = self.batches
        if number == 2:
            return self.bad(texts)
        return super().embed_documents(texts)


@pytest.mark.parametrize(
    "bad",
    [
        lambda texts: [GOOD[:1]] * len(texts),  # wrong length
        lambda texts: [[math.nan] * 8 for _ in texts],
        lambda texts: [[0.5] * 8 for _ in texts][:-1],  # one vector short
        lambda texts: ["AAECAwQF" for _ in texts],
        lambda texts: [[] for _ in texts],
    ],
    ids=["wrong-length", "nan", "short", "base64", "empty"],
)
async def test_a_malformed_batch_fails_the_job_and_stores_nothing(bad):
    embeddings = OneBadBatch(8, bad)
    service, vectors = ingestion(embeddings, embedding_dimensions=8)

    job = await service.submit(
        ALICE,
        filename="notes.txt",
        content=TEXT,
        classification=Classification.INTERNAL,
        doc_id=None,
    )
    await service.wait_idle()
    failed = await service.get_job(ALICE, job.job_id)

    assert embeddings.batches >= 2  # the good first batch was embedded, then the bad one arrived
    assert failed.status is JobStatus.FAILED
    assert failed.error.startswith("UPSTREAM_MODEL_ERROR: ")
    assert await vectors.count("tenant-a") == 0
    assert await vectors.get_document_unscoped("tenant-a", job.doc_id) is None


async def test_a_ragged_batch_with_dimensions_unset_fails_the_job_and_stores_nothing():
    def ragged(texts):
        return [[0.5] * 8] + [[0.5] * 4 for _ in texts[1:]]

    embeddings = OneBadBatch(8, ragged)
    service, vectors = ingestion(embeddings)  # EMBEDDING_DIMENSIONS unset: the production default

    job = await service.submit(
        ALICE,
        filename="notes.txt",
        content=TEXT,
        classification=Classification.INTERNAL,
        doc_id=None,
    )
    await service.wait_idle()
    failed = await service.get_job(ALICE, job.job_id)

    assert failed.status is JobStatus.FAILED
    assert failed.error.startswith("UPSTREAM_MODEL_ERROR: ")
    assert await vectors.count("tenant-a") == 0


async def test_batches_of_different_widths_fail_the_job_and_store_nothing():
    # each batch is internally consistent (8-wide, then 4-wide); only a check across batches
    # sees that one document would hold two vector widths
    def narrower(texts):
        return [[0.5] * 4 for _ in texts]

    embeddings = OneBadBatch(8, narrower)
    service, vectors = ingestion(embeddings)  # EMBEDDING_DIMENSIONS unset

    job = await service.submit(
        ALICE,
        filename="notes.txt",
        content=TEXT,
        classification=Classification.INTERNAL,
        doc_id=None,
    )
    await service.wait_idle()
    failed = await service.get_job(ALICE, job.job_id)

    assert embeddings.batches >= 3
    assert failed.status is JobStatus.FAILED
    assert failed.error.startswith("UPSTREAM_MODEL_ERROR: ")
    assert "across batches" in failed.error
    assert await vectors.count("tenant-a") == 0


async def test_a_good_run_with_the_same_service_stores_the_chunks():
    service, vectors = ingestion(HashingEmbeddings(8), embedding_dimensions=8)

    job = await service.submit(
        ALICE,
        filename="notes.txt",
        content=TEXT,
        classification=Classification.INTERNAL,
        doc_id=None,
    )
    await service.wait_idle()

    assert (await service.get_job(ALICE, job.job_id)).status is JobStatus.COMPLETED
    assert await vectors.count("tenant-a") > 0


async def test_the_configured_dimension_rejects_a_model_of_another_width_at_ingest():
    service, vectors = ingestion(HashingEmbeddings(16), embedding_dimensions=8)

    job = await service.submit(
        ALICE,
        filename="notes.txt",
        content=TEXT,
        classification=Classification.INTERNAL,
        doc_id=None,
    )
    await service.wait_idle()

    assert (await service.get_job(ALICE, job.job_id)).status is JobStatus.FAILED
    assert await vectors.count("tenant-a") == 0


@pytest.mark.parametrize(
    "failure",
    [
        KeyError("data"),
        TypeError("'NoneType' object is not iterable"),  # `data` present but null
        AttributeError("'str' object has no attribute 'model_dump'"),  # a 200 that is not JSON
        IndexError("list index out of range"),  # an empty `data` list read for a single query
    ],
    ids=lambda failure: type(failure).__name__,
)
async def test_every_shape_error_of_the_sdk_is_a_malformed_response_with_kind_malformed(failure):
    embedder, _ = make(ScriptedEmbeddings(raises=failure))

    for call in (
        lambda: embedder.embed_documents(["a"]),
        lambda: embedder.embed_query("q"),
        lambda: embedder.aembed_documents(["a"]),
        lambda: embedder.aembed_query("q"),
    ):
        with pytest.raises(UpstreamModelError) as error:
            result = call()
            if hasattr(result, "__await__"):
                await result
        assert error.value.details["kind"] == "malformed"
        assert error.value.__cause__ is failure  # chained, so a log shows what really happened


async def test_a_transport_or_status_error_is_not_relabelled_malformed():
    class Unreachable(Exception):
        pass

    embedder, _ = make(ScriptedEmbeddings(raises=Unreachable("down")))

    with pytest.raises(Unreachable):
        await embedder.aembed_documents(["a"])


async def test_a_caller_bug_is_not_relabelled_as_a_malformed_response():
    # the TypeError comes from building the request ("" + None), not from parsing a response
    embedder, _ = make(ScriptedEmbeddings())

    with pytest.raises(TypeError):
        embedder.embed_documents([None])
    with pytest.raises(TypeError):
        embedder.embed_query(None)
    with pytest.raises(TypeError):
        await embedder.aembed_documents([None])
    with pytest.raises(TypeError):
        await embedder.aembed_query(None)
