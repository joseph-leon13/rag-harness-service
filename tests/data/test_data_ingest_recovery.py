"""Durable-upload service behavior over the in-memory backend: submit stores before 202, delete on
terminal state, put-failure refusal, resume semantics and the maintenance wiring."""

import asyncio
import dataclasses
import hashlib
import logging
import threading
from datetime import UTC, datetime, timedelta

import pytest
from langchain_core.embeddings import Embeddings

from rag_harness_service.core.exceptions import ServiceUnavailableError
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.models.domain import IngestJob, JobStatus, StoredUpload
from rag_harness_service.repositories.memory import (
    InMemoryBlobStore,
    InMemoryJobRepository,
    InMemoryVectorRepository,
)
from rag_harness_service.services.ingestion import (
    INGEST_UPLOAD_CORRUPT_ERROR,
    INGEST_UPLOAD_MISSING_ERROR,
    INGEST_UPLOAD_STORE_FAILED_ERROR,
    IngestionService,
)
from rag_harness_service.services.job_maintenance import JobMaintenance
from tests.authzhelpers import default_engine
from tests.fakes import FakeModelProvider, HashingEmbeddings, make_settings

ALICE = Identity("tenant-a", "alice", Classification.INTERNAL)
TEXT = (b"The quick brown fox jumps over the lazy dog. " * 40) + b"Needle sentence about llamas."


class FakeBreaker:
    def __init__(self, fail: Exception | None = None) -> None:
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
    def get(self, name):
        return FakeBreaker()


class BlockingEmbeddings(HashingEmbeddings):
    def __init__(self) -> None:
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()

    def embed_documents(self, texts):
        self.started.set()
        self.release.wait(timeout=5)
        return super().embed_documents(texts)


def build(
    embeddings: Embeddings | None = None,
    *,
    jobs: InMemoryJobRepository | None = None,
    blobs: InMemoryBlobStore | None = None,
    **settings_overrides,
):
    settings = make_settings(chunk_size=200, chunk_overlap=20, **settings_overrides)
    jobs = jobs or InMemoryJobRepository()
    blobs = blobs or InMemoryBlobStore()
    vectors = InMemoryVectorRepository(jobs=jobs)
    service = IngestionService(
        policy=default_engine(),
        settings=settings,
        vectors=vectors,
        jobs=jobs,
        blobs=blobs,
        models=FakeModelProvider(embeddings=embeddings or HashingEmbeddings()),
        breakers=FakeBreakers(),
    )
    return service, jobs, vectors, blobs


async def _submit(service, content=TEXT, identity=ALICE, classification=Classification.INTERNAL):
    return await service.submit(
        identity,
        filename="notes.txt",
        content=content,
        classification=classification,
        doc_id=None,
        content_type="text/plain",
    )


def make_job(job_id, tenant="tenant-a", status=JobStatus.QUEUED) -> IngestJob:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    return IngestJob(
        job_id=job_id,
        tenant_id=tenant,
        user_id="alice",
        doc_id=f"doc-{job_id}",
        source_name="a.txt",
        classification=Classification.INTERNAL,
        status=status,
        created_at=now,
        updated_at=now,
    )


def make_upload(
    job_id,
    tenant="tenant-a",
    content=b"bytes",
    sha=None,
    roles=frozenset(),
    clearance=Classification.INTERNAL,
) -> StoredUpload:
    return StoredUpload(
        tenant_id=tenant,
        job_id=job_id,
        content=content,
        content_type="text/plain",
        content_sha256=sha if sha is not None else hashlib.sha256(content).hexdigest(),
        submitter_clearance=clearance,
        submitter_roles=roles,
    )


async def test_submit_stores_the_bytes_before_returning():
    embeddings = BlockingEmbeddings()
    service, jobs, _, blobs = build(embeddings)

    job = await _submit(service)
    for _ in range(200):  # let the task reach the blocking embedding call
        if embeddings.started.is_set():
            break
        await asyncio.sleep(0.01)
    assert embeddings.started.is_set()

    # The 202 was already produced; the bytes must be in the store while the job is in flight.
    stored = await blobs.get(job.tenant_id, job.job_id)
    assert stored is not None and stored.content == TEXT
    assert stored.content_sha256 == hashlib.sha256(TEXT).hexdigest()

    embeddings.release.set()
    await service.wait_idle()


async def test_completed_job_deletes_the_upload():
    service, jobs, _, blobs = build()

    job = await _submit(service)
    await service.wait_idle()

    assert (await jobs.get(job.tenant_id, job.job_id)).status is JobStatus.COMPLETED
    assert await blobs.get(job.tenant_id, job.job_id) is None


async def test_failed_job_deletes_the_upload():
    service, jobs, _, blobs = build()

    job = await _submit(service, content=b"   \n\n  ")  # empty text -> IngestionError
    await service.wait_idle()

    assert (await jobs.get(job.tenant_id, job.job_id)).status is JobStatus.FAILED
    assert await blobs.get(job.tenant_id, job.job_id) is None


class FailingBlobStore(InMemoryBlobStore):
    async def put(self, upload):
        raise RuntimeError("secret-canary")


async def test_put_failure_marks_the_job_failed_and_raises_without_starting_a_task(caplog):
    caplog.set_level(logging.DEBUG)
    service, jobs, _, _ = build(blobs=FailingBlobStore())

    with pytest.raises(ServiceUnavailableError) as raised:
        await _submit(service)

    assert raised.value.http_status == 503
    jobs_list = list(jobs._jobs.values())
    assert len(jobs_list) == 1
    job = jobs_list[0]
    assert job.status is JobStatus.FAILED
    assert job.error == INGEST_UPLOAD_STORE_FAILED_ERROR
    # no task was started
    assert list(service._tasks) == []
    assert list(service.active_job_keys()) == []
    for record in caplog.records:
        text = caplog.handler.format(record)
        assert "secret-canary" not in text


async def test_aclose_leaves_the_job_active_and_the_upload_in_place():
    embeddings = BlockingEmbeddings()
    service, jobs, _, blobs = build(embeddings)
    job = await _submit(service)
    for _ in range(200):
        if embeddings.started.is_set():
            break
        await asyncio.sleep(0.01)
    assert embeddings.started.is_set()

    await service.aclose()
    embeddings.release.set()

    left = await jobs.get(job.tenant_id, job.job_id)
    assert left.status in (JobStatus.QUEUED, JobStatus.RUNNING)
    assert left.error is None
    assert await blobs.get(job.tenant_id, job.job_id) is not None


async def test_resume_of_a_queued_job_completes_it_and_deletes_the_upload():
    service, jobs, vectors, blobs = build()
    await jobs.create(make_job("j1"))
    await blobs.put(make_upload("j1", content=TEXT))

    started = await service.resume([("tenant-a", "j1")])
    await service.wait_idle()

    assert started == 1
    assert (await jobs.get("tenant-a", "j1")).status is JobStatus.COMPLETED
    assert await vectors.count("tenant-a") > 0
    assert await blobs.get("tenant-a", "j1") is None


async def test_resume_skips_an_already_tracked_job():
    embeddings = BlockingEmbeddings()
    service, jobs, _, blobs = build(embeddings)
    job = await _submit(service)
    for _ in range(200):
        if embeddings.started.is_set():
            break
        await asyncio.sleep(0.01)
    assert embeddings.started.is_set()

    # The job is already tracked in-process; resume must not start it a second time.
    assert await service.resume([(job.tenant_id, job.job_id)]) == 0
    assert sum(1 for t in service._tasks if not t.done()) == 1

    embeddings.release.set()
    await service.wait_idle()


async def test_resume_skips_a_non_queued_job_and_an_unknown_key():
    service, jobs, _, blobs = build()
    await jobs.create(make_job("completed", status=JobStatus.COMPLETED))
    await blobs.put(make_upload("completed", content=TEXT))

    assert await service.resume([("tenant-a", "completed"), ("tenant-a", "missing")]) == 0
    assert (await jobs.get("tenant-a", "completed")).status is JobStatus.COMPLETED


async def test_resume_refuses_a_missing_upload():
    service, jobs, _, blobs = build()
    await jobs.create(make_job("j1"))  # no upload

    assert await service.resume([("tenant-a", "j1")]) == 0
    failed = await jobs.get("tenant-a", "j1")
    assert failed.status is JobStatus.FAILED
    assert failed.error == INGEST_UPLOAD_MISSING_ERROR


async def test_resume_refuses_a_sha_mismatch():
    service, jobs, _, blobs = build()
    await jobs.create(make_job("j1"))
    await blobs.put(make_upload("j1", content=b"bytes", sha="0" * 64))

    assert await service.resume([("tenant-a", "j1")]) == 0
    failed = await jobs.get("tenant-a", "j1")
    assert failed.status is JobStatus.FAILED
    assert failed.error == INGEST_UPLOAD_CORRUPT_ERROR
    assert await blobs.get("tenant-a", "j1") is None


async def test_resume_refuses_an_unbuildable_identity():
    service, jobs, _, blobs = build()
    await jobs.create(make_job("j1"))
    # Bypass put's NUL check by writing directly into the store's private dict (contract: roles
    # with NUL cannot rebuild an Identity).
    blobs._store[("tenant-a", "j1")] = make_upload("j1", roles=frozenset({"bad\x00"}))

    assert await service.resume([("tenant-a", "j1")]) == 0
    failed = await jobs.get("tenant-a", "j1")
    assert failed.status is JobStatus.FAILED
    assert failed.error == INGEST_UPLOAD_CORRUPT_ERROR
    assert await blobs.get("tenant-a", "j1") is None


async def test_resumed_job_uses_the_snapshot_identity_for_the_replace_guard():
    # Seed a RESTRICTED document owned by alice, then resume a PUBLIC job whose snapshot carries
    # the admin role: the declassification is allowed only because of the stored roles.
    service, jobs, vectors, blobs = build()
    RESTRICTED_USER = Identity("tenant-a", "alice", Classification.RESTRICTED)
    seeded = await service.submit(
        RESTRICTED_USER,
        filename="a.txt",
        content=TEXT,
        classification=Classification.RESTRICTED,
        doc_id="doc",
        content_type="text/plain",
    )
    await service.wait_idle()

    job = dataclasses.replace(
        make_job("resume"), doc_id="doc", classification=Classification.PUBLIC
    )
    await jobs.create(job)
    await blobs.put(
        StoredUpload(
            tenant_id="tenant-a",
            job_id="resume",
            content=b"overwrite body " * 20,
            content_type="text/plain",
            content_sha256=hashlib.sha256(b"overwrite body " * 20).hexdigest(),
            submitter_clearance=Classification.RESTRICTED,
            submitter_roles=frozenset({"admin"}),
        )
    )

    assert await service.resume([("tenant-a", "resume")]) == 1
    await service.wait_idle()

    assert (await jobs.get("tenant-a", "resume")).status is JobStatus.COMPLETED
    info = await vectors.get_document_unscoped("tenant-a", "doc")
    assert info.classification is Classification.PUBLIC
    assert await blobs.get("tenant-a", "resume") is None
    assert seeded.job_id != "resume"


async def test_resumed_job_without_the_admin_snapshot_cannot_declassify():
    service, jobs, _, blobs = build()
    RESTRICTED_USER = Identity("tenant-a", "alice", Classification.RESTRICTED)
    await service.submit(
        RESTRICTED_USER,
        filename="a.txt",
        content=TEXT,
        classification=Classification.RESTRICTED,
        doc_id="doc",
        content_type="text/plain",
    )
    await service.wait_idle()

    job = dataclasses.replace(
        make_job("resume"), doc_id="doc", classification=Classification.PUBLIC
    )
    await jobs.create(job)
    await blobs.put(
        make_upload(
            "resume",
            content=b"overwrite body " * 20,
            roles=frozenset(),  # no admin: declassification is refused
            clearance=Classification.RESTRICTED,  # can read the document, so it reaches that rule
        )
    )

    assert await service.resume([("tenant-a", "resume")]) == 1
    await service.wait_idle()

    failed = await jobs.get("tenant-a", "resume")
    assert failed.status is JobStatus.FAILED
    assert failed.error.startswith("DECLASSIFICATION_FORBIDDEN")
    assert await blobs.get("tenant-a", "resume") is None


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 1, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


async def test_job_maintenance_claims_and_resumes_a_stale_job_end_to_end():
    clock = Clock()
    blobs = InMemoryBlobStore()
    jobs = InMemoryJobRepository(clock=clock, uploads=blobs)
    await jobs.create(make_job("stale", status=JobStatus.RUNNING))
    await blobs.put(make_upload("stale", content=TEXT))
    clock.advance(60)

    service, jobs, vectors, _ = build(jobs=jobs, blobs=blobs)
    maintenance = JobMaintenance(
        jobs=jobs,
        active_jobs=lambda: [],
        resume=service.resume,
        lease_seconds=30.0,
        heartbeat_seconds=3600.0,
        max_recoveries=2,
        recovery_batch=10,
    )

    assert await maintenance.run_once() == (0, 1, 0)
    await service.wait_idle()

    assert (await jobs.get("tenant-a", "stale")).status is JobStatus.COMPLETED
    assert await vectors.count("tenant-a") > 0
    assert await blobs.get("tenant-a", "stale") is None


async def test_per_key_isolation_keeps_a_poison_row_queued_and_unlogged(caplog):
    caplog.set_level(logging.DEBUG)

    class SelectiveFailingBlobStore(InMemoryBlobStore):
        def __init__(self, fail_keys):
            super().__init__()
            self.fail_keys = fail_keys

        async def get(self, tenant_id, job_id):
            if (tenant_id, job_id) in self.fail_keys:
                raise RuntimeError("secret-canary")
            return await super().get(tenant_id, job_id)

    blobs = SelectiveFailingBlobStore({("tenant-a", "j1")})
    jobs = InMemoryJobRepository()
    service, _, _, _ = build(jobs=jobs, blobs=blobs)
    for jid in ("j1", "j2", "j3"):
        await jobs.create(make_job(jid))
        await blobs.put(make_upload(jid, content=TEXT))

    keys = [("tenant-a", "j1"), ("tenant-a", "j2"), ("tenant-a", "j3")]
    started = await service.resume(keys)
    await service.wait_idle()

    assert started == 2
    assert (await jobs.get("tenant-a", "j1")).status is JobStatus.QUEUED
    assert (await jobs.get("tenant-a", "j2")).status is JobStatus.COMPLETED
    assert (await jobs.get("tenant-a", "j3")).status is JobStatus.COMPLETED
    blobs.fail_keys = set()  # the blip is over: the bytes must still be there
    assert await blobs.get("tenant-a", "j1") is not None
    for record in caplog.records:
        assert "secret-canary" not in logging.Formatter().format(record)
        assert "secret-canary" not in record.getMessage()


async def test_double_failure_on_put_never_leaks_the_put_error(caplog):
    caplog.set_level(logging.DEBUG)

    class FailingPutBlobStore(InMemoryBlobStore):
        async def put(self, upload):
            raise RuntimeError("secret-canary")

    class FailingUpdateJobs(InMemoryJobRepository):
        async def update(self, tenant_id, job_id, *, status, error=None, chunk_count=None):
            raise RuntimeError("other")

    service, _, _, _ = build(blobs=FailingPutBlobStore(), jobs=FailingUpdateJobs())

    with pytest.raises(ServiceUnavailableError):
        await _submit(service)

    for record in caplog.records:
        text = logging.Formatter().format(record)
        assert "secret-canary" not in text
        assert "secret-canary" not in record.getMessage()
        if record.exc_info:
            assert "secret-canary" not in logging.Formatter().formatException(record.exc_info)


async def test_submit_stores_the_real_snapshot():
    embeddings = BlockingEmbeddings()
    service, _, _, blobs = build(embeddings)
    identity = Identity(
        "tenant-a", "alice", Classification.RESTRICTED, frozenset({"admin", "writer"})
    )
    content = b"snapshot body " * 30
    job = await service.submit(
        identity,
        filename="snap.txt",
        content=content,
        classification=Classification.INTERNAL,
        doc_id="snap",
        content_type="application/x-test",
    )
    for _ in range(200):
        if embeddings.started.is_set():
            break
        await asyncio.sleep(0.01)
    assert embeddings.started.is_set()

    stored = await blobs.get(job.tenant_id, job.job_id)
    assert stored is not None
    assert stored.submitter_clearance is Classification.RESTRICTED
    assert stored.submitter_roles == frozenset({"admin", "writer"})
    assert stored.content == content
    assert stored.content_type == "application/x-test"
    assert stored.content_sha256 == hashlib.sha256(content).hexdigest()

    embeddings.release.set()
    await service.wait_idle()


async def test_low_clearance_snapshot_cannot_replace_a_higher_document():
    service, jobs, vectors, blobs = build()
    restricted = Identity("tenant-a", "alice", Classification.RESTRICTED)
    await service.submit(
        restricted,
        filename="a.txt",
        content=TEXT,
        classification=Classification.RESTRICTED,
        doc_id="doc",
        content_type="text/plain",
    )
    await service.wait_idle()
    before = await vectors.get_document_unscoped("tenant-a", "doc")
    assert before.classification is Classification.RESTRICTED

    job = dataclasses.replace(make_job("resume"), doc_id="doc")
    await jobs.create(job)
    await blobs.put(
        make_upload(
            "resume",
            content=b"overwrite body " * 20,
            clearance=Classification.INTERNAL,
            roles=frozenset({"admin"}),
        )
    )

    assert await service.resume([("tenant-a", "resume")]) == 1
    await service.wait_idle()

    failed = await jobs.get("tenant-a", "resume")
    assert failed.status is JobStatus.FAILED
    assert failed.error.startswith("CONFLICT")
    after = await vectors.get_document_unscoped("tenant-a", "doc")
    assert after.classification is Classification.RESTRICTED
    assert after.chunk_count == before.chunk_count
    assert await blobs.get("tenant-a", "resume") is None


class GatedOnMarkerEmbeddings(HashingEmbeddings):
    def __init__(self, marker: str):
        super().__init__()
        self.marker = marker
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def embed_documents(self, texts):
        self.calls += 1
        if any(self.marker in text for text in texts) and not self.started.is_set():
            self.started.set()
            assert self.release.wait(timeout=10), "gated embedding was never released"
        return super().embed_documents(texts)


async def test_resume_skips_an_already_tracked_queued_job():
    embeddings = GatedOnMarkerEmbeddings(marker="aaaa")
    service, jobs, _, blobs = build(embeddings, ingest_max_concurrent_jobs=1)
    a = await service.submit(
        ALICE,
        filename="a.txt",
        content=b"aaaa gated first " * 30,
        classification=Classification.INTERNAL,
        doc_id="a",
        content_type="text/plain",
    )
    b = await service.submit(
        ALICE,
        filename="b.txt",
        content=b"bbbb second " * 30,
        classification=Classification.INTERNAL,
        doc_id="b",
        content_type="text/plain",
    )
    for _ in range(200):
        if embeddings.started.is_set():
            break
        await asyncio.sleep(0.01)
    assert embeddings.started.is_set()
    b_job = await jobs.get("tenant-a", b.job_id)
    assert b_job.status is JobStatus.QUEUED

    tasks_before = len(service._tasks)
    assert await service.resume([(b.tenant_id, b.job_id)]) == 0
    assert len(service._tasks) == tasks_before

    embeddings.release.set()
    await service.wait_idle()

    assert (await jobs.get("tenant-a", a.job_id)).status is JobStatus.COMPLETED
    assert (await jobs.get("tenant-a", b.job_id)).status is JobStatus.COMPLETED
    assert await blobs.get("tenant-a", b.job_id) is None


async def test_plain_failure_deletes_the_upload(monkeypatch):
    service, jobs, _, blobs = build()

    async def boom(identity, job, content, content_type, embedding_model):
        raise ValueError("boom")

    monkeypatch.setattr(service, "_ingest_with_retry", boom)
    job = await _submit(service)
    await service.wait_idle()

    assert (await jobs.get(job.tenant_id, job.job_id)).status is JobStatus.FAILED
    assert await blobs.get(job.tenant_id, job.job_id) is None
