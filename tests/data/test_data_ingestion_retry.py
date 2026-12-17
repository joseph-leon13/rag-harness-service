"""Ingestion job-level retry: transient re-runs, permanent single shots, deterministic backoff."""

import asyncio
import logging
from datetime import UTC, datetime, timedelta

import psycopg
import pytest
from langchain_core.embeddings import Embeddings
from psycopg import errors as pg_errors
from psycopg_pool import PoolTimeout

from rag_harness_service.core.exceptions import CircuitOpenError, IngestionError, UpstreamModelError
from rag_harness_service.core.resilience import BreakerRegistry
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.models.domain import JobStatus
from rag_harness_service.repositories.memory import (
    InMemoryBlobStore,
    InMemoryJobRepository,
    InMemoryVectorRepository,
)
from rag_harness_service.repositories.postgres.transient import is_transient_database_error
from rag_harness_service.services.ingestion import IngestionService
from rag_harness_service.services.ingestion_retry import is_transient, retry_delay
from rag_harness_service.services.job_maintenance import JobMaintenance
from tests.authzhelpers import default_engine
from tests.fakes import FakeModelProvider, HashingEmbeddings, make_settings

ALICE = Identity("tenant-a", "alice", Classification.INTERNAL)
TEXT = (b"The quick brown fox jumps over the lazy dog. " * 40) + b"Needle sentence about llamas."


class FakeBreaker:
    def __init__(self, name: str, fail: Exception | None = None) -> None:
        self.name = name
        self.calls = 0
        self.fail = fail

    def seconds_until_probe(self) -> float:
        return 0.0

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
        policy=default_engine(),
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


# --- database blips ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc",
    [
        psycopg.OperationalError("connection lost"),  # no SQLSTATE: the client lost the server
        pg_errors.AdminShutdown(),
        pg_errors.CannotConnectNow(),
        pg_errors.QueryCanceled(),  # a statement timeout
        pg_errors.ConnectionFailure(),
        pg_errors.SerializationFailure(),
        pg_errors.DeadlockDetected(),
        pg_errors.TooManyConnections(),
        pg_errors.OutOfMemory(),  # class 53, no name hint
        pg_errors.DiskFull(),
        pg_errors.ProtocolViolation(),  # class 08, no name hint
        pg_errors.LockNotAvailable(),
        pg_errors.IoError(),
        PoolTimeout(),
    ],
    ids=lambda exc: type(exc).__name__,
)
def test_is_transient_accepts_database_blips(exc):
    assert is_transient(exc)


@pytest.mark.parametrize(
    "exc",
    [
        pg_errors.UniqueViolation(),
        pg_errors.ForeignKeyViolation(),
        pg_errors.InvalidTextRepresentation(),
        pg_errors.InsufficientPrivilege(),
        pg_errors.ProgramLimitExceeded(),  # an OperationalError, but `54` repeats on every run
        pg_errors.ObjectInUse(),
        pg_errors.InFailedSqlTransaction(),
        psycopg.ProgrammingError("bad sql"),
    ],
    ids=lambda exc: type(exc).__name__,
)
def test_is_transient_rejects_permanent_database_errors(exc):
    assert not is_transient(exc)


def test_the_database_rule_alone_pins_its_rows():
    """The upstream class-name rule also matches some of these: check the database rule alone."""
    for exc in (PoolTimeout(), pg_errors.OutOfMemory(), pg_errors.ProtocolViolation()):
        assert is_transient_database_error(exc), type(exc).__name__
    assert not is_transient_database_error(ValueError("x"))


class FlakyVectors(InMemoryVectorRepository):
    """The first `failures` document writes raise `error`; later ones store normally."""

    def __init__(self, error: Exception, failures: int) -> None:
        super().__init__()
        self.error = error
        self.failures = failures
        self.writes = 0

    async def upsert_document(self, *args, **kwargs):
        self.writes += 1
        if self.writes <= self.failures:
            raise self.error
        return await super().upsert_document(*args, **kwargs)


def _build_with(vectors, *, sleep, **settings_overrides):
    settings = make_settings(chunk_size=200, chunk_overlap=20, **settings_overrides)
    jobs = RecordingJobs()
    service = IngestionService(
        policy=default_engine(),
        settings=settings,
        vectors=vectors,
        jobs=jobs,
        blobs=InMemoryBlobStore(),
        models=FakeModelProvider(embeddings=HashingEmbeddings()),
        breakers=FakeBreakers(),
        sleep=sleep,
    )
    return service, jobs


async def test_a_database_blip_is_retried_and_the_job_completes():
    vectors = FlakyVectors(pg_errors.AdminShutdown(), failures=1)
    sleep = RecordingSleep()
    service, jobs = _build_with(vectors, sleep=sleep, ingest_retry_max_attempts=3)

    job = await _submit(service)
    await service.wait_idle()

    done = await service.get_job(ALICE, job.job_id)
    assert done.status is JobStatus.COMPLETED
    assert vectors.writes == 2
    assert sleep.delays == [retry_delay(job.job_id, 1, 5.0, 60.0)]
    assert await vectors.count("tenant-a") == done.chunk_count


async def test_a_permanent_database_error_fails_at_once():
    vectors = FlakyVectors(pg_errors.UniqueViolation(), failures=100)
    sleep = RecordingSleep()
    service, _ = _build_with(vectors, sleep=sleep, ingest_retry_max_attempts=3)

    job = await _submit(service)
    await service.wait_idle()

    failed = await service.get_job(ALICE, job.job_id)
    assert failed.status is JobStatus.FAILED
    assert vectors.writes == 1
    assert sleep.delays == []


# --- the retry wait against the lease, the sweep and recovery -----------------------------------


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 1, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


LEASE_SECONDS = 30.0


def _durable_service(jobs, blobs, embeddings, *, sleep=None, vectors=None):
    settings = make_settings(
        chunk_size=200, chunk_overlap=20, embed_batch_size=256, ingest_retry_max_attempts=3
    )
    vectors = vectors or InMemoryVectorRepository()
    service = IngestionService(
        policy=default_engine(),
        settings=settings,
        vectors=vectors,
        jobs=jobs,
        blobs=blobs,
        models=FakeModelProvider(embeddings=embeddings),
        breakers=FakeBreakers(),
        sleep=sleep,
    )
    return service, vectors


def _maintenance(jobs, service):
    return JobMaintenance(
        jobs=jobs,
        active_jobs=service.active_job_keys,
        resume=service.resume,
        lease_seconds=LEASE_SECONDS,
        heartbeat_seconds=3600.0,
        max_recoveries=2,
        recovery_batch=10,
    )


async def test_a_job_waiting_to_retry_is_heartbeated_and_never_claimed_or_swept():
    clock = Clock()
    blobs = InMemoryBlobStore()
    jobs = InMemoryJobRepository(clock=clock, uploads=blobs)
    sleep = BlockingSleep()
    service, _ = _durable_service(
        jobs, blobs, ScriptedEmbeddings("timeout", failures=100), sleep=sleep
    )
    maintenance = _maintenance(jobs, service)

    job = await _submit(service)
    assert await asyncio.wait_for(sleep.started.wait(), timeout=5)

    # The wait outlasts several leases: every pass heartbeats the job, so nothing claims or
    # sweeps it, and its upload stays.
    for _ in range(3):
        clock.advance(LEASE_SECONDS * 2)
        assert await maintenance.run_once() == (1, 0, 0)
    waiting = await jobs.get(ALICE.tenant_id, job.job_id)
    assert waiting.status is JobStatus.RUNNING
    assert await blobs.get(ALICE.tenant_id, job.job_id) is not None

    await service.aclose()


async def test_a_crash_during_the_retry_wait_is_resumed_by_the_next_process():
    clock = Clock()
    blobs = InMemoryBlobStore()
    jobs = InMemoryJobRepository(clock=clock, uploads=blobs)
    sleep = BlockingSleep()
    first, _ = _durable_service(
        jobs, blobs, ScriptedEmbeddings("timeout", failures=100), sleep=sleep
    )

    job = await _submit(first)
    assert await asyncio.wait_for(sleep.started.wait(), timeout=5)
    await first.aclose()  # the process stops mid-wait: the job is left for recovery
    left = await jobs.get(ALICE.tenant_id, job.job_id)
    assert left.status is JobStatus.RUNNING
    assert left.error is None

    # A new process over the same database: once the lease lapses it claims and resumes the job
    # with a fresh attempt budget, and the job completes.
    second, vectors = _durable_service(jobs, blobs, HashingEmbeddings())
    maintenance = _maintenance(jobs, second)
    clock.advance(LEASE_SECONDS + 1)
    assert await maintenance.run_once() == (0, 1, 0)
    await second.wait_idle()

    done = await jobs.get(ALICE.tenant_id, job.job_id)
    assert done.status is JobStatus.COMPLETED
    assert await vectors.count(ALICE.tenant_id) == done.chunk_count
    assert await blobs.get(ALICE.tenant_id, job.job_id) is None


async def test_a_plain_error_logs_its_class_at_error_and_its_text_only_at_debug(caplog):
    caplog.set_level(logging.DEBUG, logger="rag_harness_service")
    caplog.set_level(logging.DEBUG)
    canary = "canary-document-text-42"
    vectors = FlakyVectors(ValueError(canary), failures=100)
    service, _ = _build_with(vectors, sleep=RecordingSleep())

    job = await _submit(service)
    await service.wait_idle()

    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert any(job.job_id in r.getMessage() and "ValueError" in r.getMessage() for r in errors)
    for record in errors:
        assert canary not in caplog.handler.format(record)
    assert any(
        r.levelno == logging.DEBUG and r.exc_info and canary in caplog.handler.format(r)
        for r in caplog.records
    )


# --- status writes: a failed write never fails a job whose content is stored ---


class FlakyStatusJobs(InMemoryJobRepository):
    """Writes of `status` raise `error` for the first `failures` attempts; others pass through."""

    def __init__(self, status: JobStatus, error: Exception, failures: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.status = status
        self.error = error
        self.failures = failures
        self.attempts = 0

    async def update(self, tenant_id, job_id, *, status, error=None, chunk_count=None):
        if status is self.status:
            self.attempts += 1
            if self.attempts <= self.failures:
                raise self.error
        return await super().update(
            tenant_id, job_id, status=status, error=error, chunk_count=chunk_count
        )


async def test_a_completed_write_blip_is_retried_and_the_job_completes():
    blobs = InMemoryBlobStore()
    jobs = FlakyStatusJobs(JobStatus.COMPLETED, pg_errors.AdminShutdown(), 1, uploads=blobs)
    sleep = RecordingSleep()
    service, vectors = _durable_service(jobs, blobs, HashingEmbeddings(), sleep=sleep)

    job = await _submit(service)
    await service.wait_idle()

    done = await jobs.get(ALICE.tenant_id, job.job_id)
    assert done.status is JobStatus.COMPLETED
    assert jobs.attempts == 2
    assert sleep.delays == [retry_delay(job.job_id, 1, 5.0, 60.0)]
    assert await vectors.count(ALICE.tenant_id) == done.chunk_count
    assert await blobs.get(ALICE.tenant_id, job.job_id) is None


@pytest.mark.parametrize(
    ("error", "failures"),
    # A blip is retried three times before the job is left; a permanent error is not retried.
    [(pg_errors.AdminShutdown(), 3), (pg_errors.CheckViolation(), 1)],
    ids=["blip", "permanent"],
)
async def test_a_completed_write_that_cannot_be_made_leaves_the_job_for_recovery(error, failures):
    clock = Clock()
    blobs = InMemoryBlobStore()
    jobs = FlakyStatusJobs(JobStatus.COMPLETED, error, failures, clock=clock, uploads=blobs)
    first, vectors = _durable_service(jobs, blobs, HashingEmbeddings(), sleep=RecordingSleep())

    job = await _submit(first)
    await first.wait_idle()

    # The content is stored, so the job is NOT failed, and its upload is kept for the re-run.
    left = await jobs.get(ALICE.tenant_id, job.job_id)
    assert left.status is JobStatus.RUNNING
    assert left.error is None
    assert await vectors.count(ALICE.tenant_id) > 0
    assert await blobs.get(ALICE.tenant_id, job.job_id) is not None

    # Recovery re-runs it (the upsert replaces the same chunks) and records COMPLETED.
    second, _ = _durable_service(jobs, blobs, HashingEmbeddings(), vectors=vectors)
    maintenance = _maintenance(jobs, second)
    clock.advance(LEASE_SECONDS + 1)
    assert await maintenance.run_once() == (0, 1, 0)
    await second.wait_idle()

    done = await jobs.get(ALICE.tenant_id, job.job_id)
    assert done.status is JobStatus.COMPLETED
    assert await vectors.count(ALICE.tenant_id) == done.chunk_count
    assert await blobs.get(ALICE.tenant_id, job.job_id) is None


async def test_a_running_write_blip_that_outlasts_the_attempts_leaves_the_job_queued():
    blobs = InMemoryBlobStore()
    jobs = FlakyStatusJobs(JobStatus.RUNNING, pg_errors.AdminShutdown(), 100, uploads=blobs)
    embeddings = ScriptedEmbeddings("timeout", failures=0)
    sleep = RecordingSleep()
    service, vectors = _durable_service(jobs, blobs, embeddings, sleep=sleep)

    job = await _submit(service)
    await service.wait_idle()

    left = await jobs.get(ALICE.tenant_id, job.job_id)
    assert left.status is JobStatus.QUEUED
    assert left.error is None
    assert jobs.attempts == 3
    assert len(sleep.delays) == 2
    assert embeddings.document_calls == 0
    assert await blobs.get(ALICE.tenant_id, job.job_id) is not None


async def test_a_permanent_running_write_error_still_fails_the_job():
    blobs = InMemoryBlobStore()
    jobs = FlakyStatusJobs(JobStatus.RUNNING, pg_errors.CheckViolation(), 1, uploads=blobs)
    sleep = RecordingSleep()
    service, _ = _durable_service(jobs, blobs, HashingEmbeddings(), sleep=sleep)

    job = await _submit(service)
    await service.wait_idle()

    failed = await jobs.get(ALICE.tenant_id, job.job_id)
    assert failed.status is JobStatus.FAILED
    assert sleep.delays == []


async def test_a_status_write_failure_log_line_carries_the_class_not_the_text(caplog):
    caplog.set_level(logging.DEBUG, logger="rag_harness_service")
    canary = "canary-status-text-77"
    blobs = InMemoryBlobStore()
    jobs = FlakyStatusJobs(JobStatus.COMPLETED, pg_errors.AdminShutdown(canary), 3, uploads=blobs)
    service, _ = _durable_service(jobs, blobs, HashingEmbeddings(), sleep=RecordingSleep())

    job = await _submit(service)
    await service.wait_idle()

    assert any(
        r.levelno == logging.ERROR and job.job_id in r.getMessage() and "recovery" in r.getMessage()
        for r in caplog.records
    )
    for record in caplog.records:
        assert canary not in caplog.handler.format(record)


# --- an open breaker: the retry waits it out instead of spending its attempts ---


class MonotonicClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class ClockSleep:
    """Records each delay and advances the breaker's clock by it."""

    def __init__(self, clock: MonotonicClock) -> None:
        self.clock = clock
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)
        self.clock.now += seconds


async def test_a_retry_after_an_open_breaker_waits_for_the_probe_and_completes():
    clock = MonotonicClock()
    sleep = ClockSleep(clock)
    # One failure opens the breaker for 30 s, longer than the 5 s and 10 s retry backoffs.
    settings = make_settings(
        chunk_size=200, chunk_overlap=20, embed_batch_size=256, ingest_retry_max_attempts=3
    )
    embeddings = ScriptedEmbeddings("timeout", failures=1)
    vectors = InMemoryVectorRepository()
    service = IngestionService(
        policy=default_engine(),
        settings=settings,
        vectors=vectors,
        jobs=InMemoryJobRepository(),
        blobs=InMemoryBlobStore(),
        models=FakeModelProvider(embeddings=embeddings),
        breakers=BreakerRegistry(failure_threshold=1, reset_timeout_s=30.0, clock=clock),
        sleep=sleep,
    )

    job = await _submit(service)
    await service.wait_idle()

    done = await service.get_job(ALICE, job.job_id)
    assert done.status is JobStatus.COMPLETED, done.error
    # Attempt 1 trips the breaker, so the wait is the breaker's full 30 s plus the backoff; attempt
    # 2 is the probe and succeeds. No attempt is spent on a refusal.
    assert sleep.delays == [pytest.approx(30.0 + retry_delay(job.job_id, 1, 5.0, 60.0))]
    assert await vectors.count(ALICE.tenant_id) == done.chunk_count


def test_seconds_until_probe_counts_down_and_is_zero_when_closed_or_half_open():
    clock = MonotonicClock()
    breaker = BreakerRegistry(failure_threshold=1, reset_timeout_s=30.0, clock=clock).get("b")
    assert breaker.seconds_until_probe() == 0.0

    async def fail():
        raise RuntimeError("x")

    with pytest.raises(RuntimeError):
        asyncio.run(breaker.call(fail))
    assert breaker.seconds_until_probe() == 30.0
    clock.now += 12.0
    assert breaker.seconds_until_probe() == 18.0
    clock.now += 18.0
    assert breaker.seconds_until_probe() == 0.0


async def test_a_completed_write_that_never_succeeds_fails_only_once_recovery_runs_out():
    """The documented bound: recovery re-runs the job up to its budget, then the sweep fails it
    (INGEST_INTERRUPTED) and deletes the upload; the chunks it stored stay stored."""
    clock = Clock()
    blobs = InMemoryBlobStore()
    jobs = FlakyStatusJobs(
        JobStatus.COMPLETED, pg_errors.CheckViolation(), 100, clock=clock, uploads=blobs
    )
    first, vectors = _durable_service(jobs, blobs, HashingEmbeddings(), sleep=RecordingSleep())
    job = await _submit(first)
    await first.wait_idle()

    later, _ = _durable_service(jobs, blobs, HashingEmbeddings(), vectors=vectors)
    maintenance = _maintenance(jobs, later)  # max_recoveries=2
    for _ in range(2):
        clock.advance(LEASE_SECONDS + 1)
        assert await maintenance.run_once() == (0, 1, 0)
        await later.wait_idle()
        assert (await jobs.get(ALICE.tenant_id, job.job_id)).status is JobStatus.RUNNING

    clock.advance(LEASE_SECONDS * 2)
    assert await maintenance.run_once() == (0, 0, 1)
    failed = await jobs.get(ALICE.tenant_id, job.job_id)
    assert failed.status is JobStatus.FAILED
    assert failed.error.startswith("INGEST_INTERRUPTED")
    assert jobs.attempts == 3
    assert await vectors.count(ALICE.tenant_id) > 0
    assert await blobs.get(ALICE.tenant_id, job.job_id) is None
