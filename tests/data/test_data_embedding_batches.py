"""embed_in_batches: bounded in-flight batches, order, failures, breaker."""

import threading
import time

import pytest
from langchain_core.embeddings import Embeddings

from rag_harness_service.pipelines.ingestion.embedding import embed_in_batches


class CountingEmbeddings(Embeddings):
    """Records the maximum number of embed_documents calls running at once."""

    def __init__(self, delay: float = 0.03, drop_last: bool = False) -> None:
        self.delay = delay
        self.drop_last = drop_last
        self._lock = threading.Lock()
        self.in_flight = 0
        self.max_in_flight = 0
        self.batches: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            self.batches.append(list(texts))
        time.sleep(self.delay)
        with self._lock:
            self.in_flight -= 1
        vectors = [[float(len(t)), float(int(t.removeprefix("t")))] for t in texts]
        return vectors[:-1] if self.drop_last else vectors

    def embed_query(self, text: str) -> list[float]:
        raise AssertionError("embed_query must not be used for documents")


class FakeBreaker:
    def __init__(self, fail: Exception | None = None) -> None:
        self.calls = 0
        self.fail = fail

    async def call(self, fn):
        self.calls += 1
        if self.fail:
            raise self.fail
        return await fn()


TEXTS = [f"t{i}" for i in range(23)]


async def test_in_flight_batches_never_exceed_concurrency():
    embeddings = CountingEmbeddings()

    await embed_in_batches(embeddings, TEXTS, batch_size=2, concurrency=3)

    assert 1 < embeddings.max_in_flight <= 3
    assert len(embeddings.batches) == 12


async def test_concurrency_one_serialises_batches():
    embeddings = CountingEmbeddings(delay=0.005)

    await embed_in_batches(embeddings, TEXTS, batch_size=5, concurrency=1)

    assert embeddings.max_in_flight == 1


async def test_results_keep_input_order_across_batches():
    embeddings = CountingEmbeddings()

    vectors = await embed_in_batches(embeddings, TEXTS, batch_size=4, concurrency=4)

    assert [int(v[1]) for v in vectors] == list(range(23))


async def test_batches_respect_batch_size():
    embeddings = CountingEmbeddings(delay=0)

    await embed_in_batches(embeddings, TEXTS, batch_size=10, concurrency=2)

    assert sorted(len(b) for b in embeddings.batches) == [3, 10, 10]


async def test_empty_input_makes_no_calls():
    embeddings = CountingEmbeddings()

    assert await embed_in_batches(embeddings, [], batch_size=4, concurrency=2) == []
    assert embeddings.batches == []


async def test_length_mismatch_from_provider_fails_loudly():
    with pytest.raises(ValueError, match="mismatch"):
        await embed_in_batches(
            CountingEmbeddings(drop_last=True), TEXTS, batch_size=5, concurrency=2
        )


@pytest.mark.parametrize("batch_size,concurrency", [(0, 1), (1, 0), (-1, 1)])
async def test_invalid_parameters_are_rejected(batch_size, concurrency):
    with pytest.raises(ValueError):
        await embed_in_batches(
            CountingEmbeddings(), TEXTS, batch_size=batch_size, concurrency=concurrency
        )


async def test_provider_exception_propagates():
    class Broken(CountingEmbeddings):
        def embed_documents(self, texts):
            raise RuntimeError("upstream down")

    with pytest.raises(RuntimeError, match="upstream down"):
        await embed_in_batches(Broken(), TEXTS, batch_size=5, concurrency=2)


async def test_breaker_wraps_every_batch():
    breaker = FakeBreaker()

    await embed_in_batches(
        CountingEmbeddings(delay=0), TEXTS, batch_size=10, concurrency=2, breaker=breaker
    )

    assert breaker.calls == 3


async def test_open_breaker_error_propagates_without_calling_provider():
    from rag_harness_service.core.exceptions import CircuitOpenError

    embeddings = CountingEmbeddings()

    with pytest.raises(CircuitOpenError):
        await embed_in_batches(
            embeddings,
            TEXTS,
            batch_size=10,
            concurrency=2,
            breaker=FakeBreaker(fail=CircuitOpenError("open")),
        )

    assert embeddings.batches == []


class AsyncOnlyEmbeddings(CountingEmbeddings):
    """The sync method must never be used: cancellation has to reach the HTTP request."""

    def embed_documents(self, texts):
        raise AssertionError("embed_in_batches used the sync client")

    async def aembed_documents(self, texts):
        return [[float(len(text))] for text in texts]


@pytest.mark.parametrize("with_breaker", [False, True])
async def test_batches_use_the_async_client_with_and_without_a_breaker(with_breaker):
    vectors = await embed_in_batches(
        AsyncOnlyEmbeddings(),
        TEXTS,
        batch_size=7,
        concurrency=2,
        breaker=FakeBreaker() if with_breaker else None,
    )

    assert len(vectors) == len(TEXTS)
