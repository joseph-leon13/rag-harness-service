"""Ingestion job-level retry: transient re-runs, permanent single shots, deterministic backoff."""

import asyncio
import logging

import pytest
from langchain_core.embeddings import Embeddings

from rag_harness_service.core.exceptions import CircuitOpenError, IngestionError, UpstreamModelError
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.models.domain import JobStatus
from rag_harness_service.repositories.memory import (
    InMemoryBlobStore,
    InMemoryJobRepository,
    InMemoryVectorRepository,
)
from rag_harness_service.services.ingestion import IngestionService
from rag_harness_service.services.ingestion_retry import is_transient, retry_delay
from tests.fakes import FakeModelProvider, HashingEmbeddings, make_settings

ALICE = Identity("tenant-a", "alice", Classification.INTERNAL)
TEXT = (b"The quick brown fox jumps over the lazy dog. " * 40) + b"Needle sentence about llamas."


class FakeBreaker:
    def __init__(self, name: str, fail: Exception | None = None) -> None:
        self.name = name
        self.calls = 0
        self.fail = fail

    async def call(self, fn):
        self.calls += 1
        if self.fail:
            raise self.fail
        return await fn()


class FakeBreakers:
    def __init__(self, fail: Exception | None = None) -> None:
        self.fail = fail
        self.requested: dict[str, FakeBreaker] = {}

    def get(self, name: str) -> FakeBreaker:
        return self.requested.setdefault(name, FakeBreaker(name, self.fail))


class RecordingJobs(InMemoryJobRepository):
    def __init__(self) -> None:
        super().__init__()
        self.history: list[JobStatus] = []

    async def update(self, tenant_id, job_id, *, status, error=None, chunk_count=None):
        self.history.append(status)
        return await super().update(
            tenant_id, job_id, status=status, error=error, chunk_count=chunk_count
        )


def transient_error(kind: str) -> UpstreamModelError:
    return UpstreamModelError("embedding call failed: X", details={"kind": kind})


class ScriptedEmbeddings(HashingEmbeddings):
    """Fails `failures` times with `kind`, then behaves like a normal hasher."""

    def __init__(self, kind: str, failures: int) -> None:
        super().__init__()
        self.kind = kind
        self.failures = failures
        self.document_calls = 0

    def embed_documents(self, texts):
        self.document_calls += 1
        if self.document_calls <= self.failures:
            raise transient_error(self.kind)
        return super().embed_documents(texts)


class LeakyTransientEmbeddings(HashingEmbeddings):
    def embed_documents(self, texts):
        # ConnectionError classifies as kind "unreachable" (transient) and the canary lives only
        # in the message, so it must never reach any log line / retry warning.
        raise ConnectionError("canary-secret-xyz req-1a2b3c arn:aws:leak")


class BlockingSleep:
    def __init__(self) -> None:
        self.delays: list[float] = []
        self.started = asyncio.Event()

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)
        self.started.set()
        await asyncio.Event().wait()  # block forever; only a cancel unblocks it


def _build(embeddings: Embeddings | None = None, *, sleep=None, **settings_overrides):
    # One embedding batch per attempt, so the number of embed calls equals the number of attempts.
    settings_overrides.setdefault("embed_batch_size", 256)
    settings = make_settings(chunk_size=200, chunk_overlap=20, **settings_overrides)
    jobs = RecordingJobs()
    vectors = InMemoryVectorRepository()
    service = IngestionService(
        settings=settings,
        vectors=vectors,
        jobs=jobs,
        blobs=InMemoryBlobStore(),
        models=FakeModelProvider(embeddings=embeddings or HashingEmbeddings()),
        breakers=FakeBreakers(),
        sleep=sleep,
    )
    return service, jobs, vectors


class RecordingSleep:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


async def _submit(service, **kwargs):
    args = {
        "filename": "notes.txt",
        "content": TEXT,
        "classification": Classification.INTERNAL,
        "doc_id": None,
    }
    args.update(kwargs)
    return await service.submit(ALICE, **args)


# --- is_transient / retry_delay units ---------------------------------------------------------


@pytest.mark.parametrize("kind", ["unreachable", "timeout", "server", "throttled"])
def test_is_transient_accepts_the_transient_kinds(kind):
    assert is_transient(transient_error(kind)) is True


@pytest.mark.parametrize("kind", ["rejected", "malformed", "unknown"])
def test_is_transient_rejects_permanent_kinds(kind):
    assert is_transient(transient_error(kind)) is False


def test_is_transient_rejects_ingestion_error_and_plain_value_error():
    assert is_transient(IngestionError("no text could be extracted from the document")) is False
    assert is_transient(ValueError("boom")) is False


def test_is_transient_accepts_circuit_open_error():
    assert is_transient(CircuitOpenError("open")) is True


def test_retry_delay_doubles_then_caps():
    assert retry_delay("job", 1, 5.0, 60.0) < retry_delay("job", 2, 5.0, 60.0)
    assert retry_delay("job", 2, 5.0, 60.0) < retry_delay("job", 3, 5.0, 60.0)
    # attempt 1 is base * 2**0 = 5; attempt 2 is 10; attempt 3 is 20; neither exceeds cap 60.
    assert 5.0 <= retry_delay("job", 1, 5.0, 60.0) <= 6.25
    assert 10.0 <= retry_delay("job", 2, 5.0, 60.0) <= 12.5
    assert 20.0 <= retry_delay("job", 3, 5.0, 60.0) <= 25.0


def test_retry_delay_jitter_is_within_25_percent_and_never_above_cap():
    for attempt in range(1, 8):
        exponential = min(60.0, 5.0 * 2 ** (attempt - 1))
        delay = retry_delay("job", attempt, 5.0, 60.0)
        assert delay <= exponential * 1.25
        assert delay <= 60.0


def test_retry_delay_never_surpasses_the_cap_even_once_capping_is_reached():
    # With base 5 and cap 60, attempt 4 onward hit the cap; jitter must not push past 60.
    assert retry_delay("job", 4, 5.0, 60.0) <= 60.0
    assert retry_delay("job", 5, 5.0, 60.0) <= 60.0
    # At a very small cap the delay is exactly the cap.
    assert retry_delay("job", 1, 500.0, 1.0) == 1.0


def test_retry_delay_is_deterministic_and_varies_by_job_and_attempt():
    assert retry_delay("job-a", 1, 5.0, 60.0) == retry_delay("job-a", 1, 5.0, 60.0)
    assert retry_delay("job-a", 1, 5.0, 60.0) != retry_delay("job-a", 2, 5.0, 60.0)
    assert retry_delay("job-a", 1, 5.0, 60.0) != retry_delay("job-b", 1, 5.0, 60.0)


# --- service-level retry behavior -------------------------------------------------------------


async def test_transient_then_success_completes_and_stores_chunks_once():
    embeddings = ScriptedEmbeddings("timeout", failures=2)
    sleep = RecordingSleep()
    service, jobs, vectors = _build(embeddings, sleep=sleep, ingest_retry_max_attempts=4)

    job = await _submit(service)
    await service.wait_idle()

    done = await service.get_job(ALICE, job.job_id)
    assert done.status is JobStatus.COMPLETED
    # Calls per successful attempt are a property of the pipeline, so measure them on a clean run.
    clean = ScriptedEmbeddings("timeout", failures=0)
    clean_service, _, _ = _build(clean)
    await _submit(clean_service)
    await clean_service.wait_idle()
    # Each failing attempt stops at its first embed call (the scripted failure), then one clean run.
    assert embeddings.document_calls == 2 + clean.document_calls
    assert sleep.delays == [
        retry_delay(job.job_id, 1, 5.0, 60.0),
        retry_delay(job.job_id, 2, 5.0, 60.0),
    ]
    assert jobs.history == [JobStatus.RUNNING, JobStatus.COMPLETED]
    assert await vectors.count("tenant-a") == done.chunk_count
    assert done.chunk_count and done.chunk_count > 1


async def test_always_transient_fails_after_exactly_max_attempts_with_suffix_and_nothing_stored():
    embeddings = ScriptedEmbeddings("server", failures=100)
    sleep = RecordingSleep()
    service, jobs, vectors = _build(embeddings, sleep=sleep)  # default max attempts == 3

    job = await _submit(service)
    await service.wait_idle()

    failed = await service.get_job(ALICE, job.job_id)
    assert failed.status is JobStatus.FAILED
    assert failed.error == (
        "UPSTREAM_MODEL_ERROR: embedding call failed: X (kind=server) (after 3 attempts)"
    )
    assert embeddings.document_calls == 3
    assert len(sleep.delays) == 2  # sleeps between attempt 1->2 and 2->3, then give up
    assert await vectors.count("tenant-a") == 0


async def test_permanent_rejected_failure_is_a_single_attempt_with_no_sleep():
    embeddings = ScriptedEmbeddings("rejected", failures=100)
    sleep = RecordingSleep()
    service, _, vectors = _build(embeddings, sleep=sleep)

    job = await _submit(service)
    await service.wait_idle()

    failed = await service.get_job(ALICE, job.job_id)
    assert failed.status is JobStatus.FAILED
    assert failed.error == "UPSTREAM_MODEL_ERROR: embedding call failed: X (kind=rejected)"
    assert embeddings.document_calls == 1
    assert sleep.delays == []
    assert await vectors.count("tenant-a") == 0


async def test_empty_document_is_one_attempt_no_retry():
    sleep = RecordingSleep()
    service, _, _ = _build(sleep=sleep)

    job = await _submit(service, content=b"   \n\n  ")
    await service.wait_idle()

    failed = await service.get_job(ALICE, job.job_id)
    assert failed.status is JobStatus.FAILED
    assert "no text" in failed.error
    assert sleep.delays == []


async def test_max_attempts_one_does_not_retry():
    embeddings = ScriptedEmbeddings("timeout", failures=100)
    sleep = RecordingSleep()
    service, _, _ = _build(embeddings, sleep=sleep, ingest_retry_max_attempts=1)

    job = await _submit(service)
    await service.wait_idle()

    failed = await service.get_job(ALICE, job.job_id)
    assert failed.status is JobStatus.FAILED
    assert failed.error == "UPSTREAM_MODEL_ERROR: embedding call failed: X (kind=timeout)"
    assert embeddings.document_calls == 1
    assert sleep.delays == []


async def test_cancel_during_the_sleep_leaves_the_job_for_recovery():
    embeddings = ScriptedEmbeddings("timeout", failures=100)
    sleep = BlockingSleep()
    service, jobs, _ = _build(embeddings, sleep=sleep, ingest_retry_max_attempts=3)

    job = await _submit(service)
    # Wait until the retry sleep is actually running, then cancel the task mid-wait.
    assert await asyncio.wait_for(sleep.started.wait(), timeout=5)
    (task,) = service._tasks
    task.cancel()

    await service.wait_idle()
    left = await jobs.get(ALICE.tenant_id, job.job_id)
    assert left.status in (JobStatus.QUEUED, JobStatus.RUNNING)
    assert left.error is None


async def test_retry_log_line_never_carries_exception_text(caplog):
    caplog.set_level(logging.DEBUG, logger="rag_harness_service")
    caplog.set_level(logging.DEBUG)
    sleep = RecordingSleep()
    service, _, _ = _build(LeakyTransientEmbeddings(), sleep=sleep, ingest_retry_max_attempts=3)

    job = await _submit(service)
    await service.wait_idle()

    # nothing at INFO or above carries the canary (the retry warning and the failure line only
    # ever log the kind and the type name; the traceback stays at DEBUG, matching the query path).
    secrets = ("canary-secret-xyz", "req-1a2b3c", "arn:aws:leak")
    for record in caplog.records:
        if record.levelno >= logging.INFO:
            text = caplog.handler.format(record)
            for secret in secrets:
                assert secret not in text, record.name
    # the retry warning names the job id, the kind and the delay, nothing from the exception text
    warnings = [
        r
        for r in caplog.records
        if r.name == "rag_harness_service.services.ingestion" and r.levelno == logging.WARNING
    ]
    assert len(warnings) == 2
    for record in warnings:
        message = record.getMessage()
        assert job.job_id in message
        assert "kind=unreachable" in message
        assert "retrying in" in message
        for secret in secrets:
            assert secret not in message
