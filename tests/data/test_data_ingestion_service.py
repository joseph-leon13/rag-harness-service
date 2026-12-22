"""IngestionService: synchronous refusals, job states, off-loop parsing, tenant scoping."""

import asyncio
import logging
import threading

import pytest
from langchain_core.embeddings import Embeddings

from rag_harness_service.core.exceptions import (
    ClearanceExceededError,
    ConflictError,
    DeclassificationForbiddenError,
    DocumentOwnershipError,
    InvalidRequestError,
    JobNotFoundError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
)
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.models.domain import JobStatus
from rag_harness_service.repositories.memory import (
    InMemoryBlobStore,
    InMemoryJobRepository,
    InMemoryVectorRepository,
)
from rag_harness_service.services import ingestion as ingestion_module
from rag_harness_service.services.ingestion import IngestionService, content_doc_id
from tests.authzhelpers import default_engine, scope_allowing
from tests.fakes import FakeModelProvider, HashingEmbeddings, make_settings

ALICE = Identity("tenant-a", "alice", Classification.INTERNAL)
BOB = Identity("tenant-b", "bob", Classification.INTERNAL)
ALLOWED = frozenset({Classification.PUBLIC, Classification.INTERNAL})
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
    """Satisfies the BreakerRegistry contract (get(name))."""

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


class FailingEmbeddings(HashingEmbeddings):
    def embed_documents(self, texts):
        raise RuntimeError("upstream exploded " + "x" * 800)


class BlockingEmbeddings(HashingEmbeddings):
    def __init__(self) -> None:
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()

    def embed_documents(self, texts):
        self.started.set()
        self.release.wait(timeout=5)
        return super().embed_documents(texts)


def build(embeddings: Embeddings | None = None, breakers=None, **settings_overrides):
    settings = make_settings(chunk_size=200, chunk_overlap=20, **settings_overrides)
    jobs = RecordingJobs()
    vectors = InMemoryVectorRepository(jobs=jobs)
    blobs = InMemoryBlobStore()
    service = IngestionService(
        policy=default_engine(),
        settings=settings,
        vectors=vectors,
        jobs=jobs,
        blobs=blobs,
        models=FakeModelProvider(embeddings=embeddings or HashingEmbeddings()),
        breakers=breakers or FakeBreakers(),
    )
    return service, jobs, vectors


async def submit(service, identity=ALICE, **kwargs):
    args = {
        "filename": "notes.txt",
        "content": TEXT,
        "classification": Classification.INTERNAL,
        "doc_id": None,
    }
    args.update(kwargs)
    return await service.submit(identity, **args)


async def test_default_doc_id_is_a_stable_hash_of_caller_and_bytes_not_the_file_stem():
    service, _, _ = build()

    first = await submit(service, filename="notes.txt")
    second = await submit(service, filename="renamed.txt")
    other = await submit(service, content=TEXT + b"!")
    await service.wait_idle()

    assert first.doc_id == second.doc_id == content_doc_id(ALICE, TEXT)
    assert len(first.doc_id) == 32
    assert first.doc_id != "notes"
    assert other.doc_id != first.doc_id


async def test_explicit_valid_doc_id_is_used():
    service, _, vectors = build()

    job = await submit(service, doc_id="policy-2026.v1")
    await service.wait_idle()

    assert job.doc_id == "policy-2026.v1"
    assert await vectors.count("tenant-a") > 0


@pytest.mark.parametrize("bad", ["", "has space", "a/b", "../x", "x" * 129, "ünï", "a:b"])
async def test_invalid_doc_id_is_refused_before_any_job_exists(bad):
    service, jobs, _ = build()

    with pytest.raises(InvalidRequestError):
        await submit(service, doc_id=bad)

    assert jobs.history == []


async def test_clearance_exceeded_raises_and_creates_nothing():
    service, jobs, vectors = build()

    with pytest.raises(ClearanceExceededError):
        await submit(service, classification=Classification.RESTRICTED)

    await service.wait_idle()
    assert jobs.history == []
    assert await vectors.count("tenant-a") == 0


async def test_classification_at_clearance_is_accepted():
    service, _, _ = build()

    job = await submit(service, classification=Classification.INTERNAL)

    assert job.classification is Classification.INTERNAL
    await service.wait_idle()


async def test_oversized_upload_is_refused():
    service, jobs, _ = build(max_upload_bytes=100)

    with pytest.raises(PayloadTooLargeError):
        await submit(service, content=b"x" * 101)

    assert jobs.history == []


async def test_upload_exactly_at_limit_is_accepted():
    service, _, _ = build(max_upload_bytes=100)

    await submit(service, content=b"x" * 100)

    await service.wait_idle()


@pytest.mark.parametrize("filename", ["run.exe", "noext", "a.txt.sh"])
async def test_unsupported_suffix_is_refused(filename):
    service, jobs, _ = build()

    with pytest.raises(UnsupportedMediaTypeError):
        await submit(service, filename=filename)

    assert jobs.history == []


async def test_job_goes_queued_running_completed_with_chunk_count_and_metadata():
    service, jobs, vectors = build()

    job = await submit(service)
    assert job.status is JobStatus.QUEUED

    await service.wait_idle()
    done = await service.get_job(ALICE, job.job_id)

    assert jobs.history == [JobStatus.RUNNING]  # completion commits with the document
    assert done.status is JobStatus.COMPLETED
    assert done.error is None
    assert done.chunk_count and done.chunk_count > 1
    assert await vectors.count("tenant-a") == done.chunk_count

    embedder = HashingEmbeddings()
    hits = await vectors.search(
        "tenant-a",
        embedder.embed_query("Needle sentence about llamas"),
        embedding_model="embed",
        scope=scope_allowing("tenant-a", ALLOWED),
        top_k=1,
    )
    chunk = hits[0].chunk
    assert chunk.chunk_id.startswith(f"{job.doc_id}#")
    assert chunk.classification is Classification.INTERNAL
    assert chunk.metadata["source_name"] == "notes.txt"
    assert chunk.metadata["embedding_model"] == "embed"
    assert "chunk_index" in chunk.metadata


async def test_parse_and_chunk_run_off_the_event_loop_thread(monkeypatch):
    loop_thread = threading.get_ident()
    seen: dict[str, int] = {}
    real_parse, real_chunk = ingestion_module.parse_bytes, ingestion_module.chunk_text

    def spy_parse(*args, **kwargs):
        seen["parse"] = threading.get_ident()
        return real_parse(*args, **kwargs)

    def spy_chunk(*args, **kwargs):
        seen["chunk"] = threading.get_ident()
        return real_chunk(*args, **kwargs)

    class SpyEmbeddings(HashingEmbeddings):
        def embed_documents(self, texts):
            seen["embed"] = threading.get_ident()
            return super().embed_documents(texts)

    monkeypatch.setattr(ingestion_module, "parse_bytes", spy_parse)
    monkeypatch.setattr(ingestion_module, "chunk_text", spy_chunk)
    service, _, _ = build(embeddings=SpyEmbeddings())

    await submit(service)
    await service.wait_idle()

    assert set(seen) == {"parse", "chunk", "embed"}
    assert all(thread != loop_thread for thread in seen.values())


async def test_embedding_failure_marks_job_failed_with_generic_error():
    service, jobs, vectors = build(embeddings=FailingEmbeddings())

    job = await submit(service)
    await service.wait_idle()
    failed = await service.get_job(ALICE, job.job_id)

    assert jobs.history == [JobStatus.RUNNING, JobStatus.FAILED]
    assert failed.status is JobStatus.FAILED
    # classified like every other model failure: the code and the kind, the exception CLASS only
    assert (
        failed.error == "UPSTREAM_MODEL_ERROR: embedding call failed: RuntimeError (kind=unknown)"
    )
    assert await vectors.count("tenant-a") == 0


class LeakyEmbeddings(HashingEmbeddings):
    def embed_documents(self, texts):
        raise RuntimeError(
            "request id req-9f8e arn:aws:service:us-east-1:123456789012:model/x "
            "https://internal.example/embed"
        )


async def test_provider_detail_never_reaches_the_job_error(caplog):
    # the package logger may carry a level set by an earlier test: set it for this one
    caplog.set_level(logging.DEBUG, logger="rag_harness_service")
    caplog.set_level(logging.DEBUG)
    service, _, _ = build(embeddings=LeakyEmbeddings())

    job = await submit(service)
    await service.wait_idle()
    failed = await service.get_job(ALICE, job.job_id)

    assert failed.status is JobStatus.FAILED
    for secret in ("req-9f8e", "arn:aws", "internal.example", "123456789012"):
        assert secret not in failed.error
    assert (
        failed.error == "UPSTREAM_MODEL_ERROR: embedding call failed: RuntimeError (kind=unknown)"
    )
    # nothing at INFO or above carries the provider text, traceback included; the ingest path
    # logs exactly one ERROR line for a typed failure, its traceback only at DEBUG
    for record in caplog.records:
        if record.levelno >= logging.INFO:
            text = caplog.handler.format(record)
            for secret in ("req-9f8e", "internal.example", "123456789012"):
                assert secret not in text, record.name
    ingest_errors = [
        r
        for r in caplog.records
        if r.name == "rag_harness_service.services.ingestion" and r.levelno >= logging.ERROR
    ]
    assert len(ingest_errors) == 1 and ingest_errors[0].exc_info is None
    assert any(r.levelno == logging.DEBUG and r.exc_info for r in caplog.records)


async def test_corrupt_pdf_fails_the_job_with_the_error_recorded():
    service, _, _ = build()

    job = await submit(service, filename="bad.pdf", content=b"%PDF-1.4 garbage")
    await service.wait_idle()

    failed = await service.get_job(ALICE, job.job_id)
    assert failed.status is JobStatus.FAILED
    assert failed.error.startswith("INGESTION_FAILED: ")


@pytest.mark.parametrize("content", [b"", b"   \n\n  "])
async def test_empty_extracted_text_fails_the_job(content):
    service, _, vectors = build()

    job = await submit(service, content=content)
    await service.wait_idle()

    failed = await service.get_job(ALICE, job.job_id)
    assert failed.status is JobStatus.FAILED
    assert "no text" in failed.error
    assert await vectors.count("tenant-a") == 0


async def test_open_breaker_fails_the_job_and_uses_the_embed_breaker_name():
    from rag_harness_service.core.exceptions import CircuitOpenError

    breakers = FakeBreakers(fail=CircuitOpenError("open"))
    # An open breaker is transient and would otherwise re-run the whole job; this test is about
    # the single-attempt classification and the breaker name, not the retry layer.
    service, _, _ = build(breakers=breakers, ingest_retry_max_attempts=1)

    job = await submit(service)
    await service.wait_idle()

    assert (await service.get_job(ALICE, job.job_id)).error.startswith("CIRCUIT_OPEN: ")
    assert list(breakers.requested) == ["embed:embed"]


async def test_healthy_run_goes_through_the_embed_breaker():
    breakers = FakeBreakers()
    service, _, _ = build(breakers=breakers, embed_batch_size=2)

    await submit(service)
    await service.wait_idle()

    assert breakers.requested["embed:embed"].calls > 1


async def test_cross_tenant_get_job_is_not_found():
    service, _, _ = build()
    job = await submit(service)
    await service.wait_idle()

    with pytest.raises(JobNotFoundError) as info:
        await service.get_job(BOB, job.job_id)

    assert info.value.http_status == 404
    with pytest.raises(JobNotFoundError):
        await service.get_job(ALICE, "missing")


async def test_same_content_in_two_tenants_does_not_collide():
    service, _, vectors = build()

    await submit(service, identity=ALICE)
    await submit(service, identity=BOB)
    await service.wait_idle()

    assert await vectors.count("tenant-a") == await vectors.count("tenant-b") > 0


async def test_reingesting_same_doc_id_replaces_chunks():
    service, _, vectors = build()
    await submit(service, doc_id="doc")
    await service.wait_idle()

    await submit(service, doc_id="doc", content=b"short replacement text")
    await service.wait_idle()

    assert await vectors.count("tenant-a") == 1


async def test_wait_idle_with_nothing_pending_returns():
    service, _, _ = build()

    await service.wait_idle()


async def test_aclose_cancels_running_work_and_leaves_it_for_recovery():
    embeddings = BlockingEmbeddings()
    service, jobs, vectors = build(embeddings=embeddings)
    job = await submit(service)
    for _ in range(200):  # let the task reach the blocking embedding call
        if embeddings.started.is_set():
            break
        await asyncio.sleep(0.01)
    assert embeddings.started.is_set()

    await service.aclose()
    embeddings.release.set()

    left = await jobs.get(ALICE.tenant_id, job.job_id)
    assert left.status in (JobStatus.QUEUED, JobStatus.RUNNING)
    assert left.error is None
    assert await vectors.count("tenant-a") == 0


async def test_aclose_before_task_starts_leaves_the_job_for_recovery():
    service, jobs, _ = build()
    job = await submit(service)

    await service.aclose()

    left = await jobs.get(ALICE.tenant_id, job.job_id)
    assert left.status in (JobStatus.QUEUED, JobStatus.RUNNING)
    assert left.error is None


# --- replace policy for an existing (tenant, doc_id) ----------------------------------------

RESTRICTED_USER = Identity("tenant-a", "carol", Classification.RESTRICTED)
ADMIN = Identity("tenant-a", "root", Classification.RESTRICTED, frozenset({"admin"}))


async def _seed(service, identity, classification, doc_id="doc-1", content=TEXT):
    job = await submit(
        service, identity, classification=classification, doc_id=doc_id, content=content
    )
    await service.wait_idle()
    return job


async def _texts(vectors, tenant="tenant-a"):
    hits = await vectors.search(
        tenant,
        HashingEmbeddings().embed_query("fox"),
        embedding_model="embed",
        scope=scope_allowing(tenant, frozenset(Classification)),
        top_k=100,
    )
    return {hit.chunk.text for hit in hits}, {hit.chunk.classification for hit in hits}


async def test_unreadable_existing_doc_is_a_409_that_hides_the_classification():
    service, jobs, vectors = build()
    await _seed(service, RESTRICTED_USER, Classification.RESTRICTED)
    before = await _texts(vectors)

    with pytest.raises(ConflictError) as raised:
        await submit(service, ALICE, doc_id="doc-1", content=b"overwrite attempt " * 20)

    assert raised.value.http_status == 409
    assert "restricted" not in str(raised.value).lower()
    assert await _texts(vectors) == before


async def test_declassifying_readable_doc_is_forbidden_for_non_admin():
    service, _, vectors = build()
    await _seed(service, RESTRICTED_USER, Classification.RESTRICTED)
    before = await _texts(vectors)

    with pytest.raises(DeclassificationForbiddenError) as raised:
        await submit(service, RESTRICTED_USER, classification=Classification.PUBLIC, doc_id="doc-1")

    assert raised.value.code == "DECLASSIFICATION_FORBIDDEN"
    assert raised.value.http_status == 403
    assert await _texts(vectors) == before


async def test_same_classification_replace_works_for_restricted_user():
    service, _, vectors = build()
    await _seed(service, RESTRICTED_USER, Classification.RESTRICTED)

    await _seed(service, RESTRICTED_USER, Classification.RESTRICTED, content=b"new body " * 30)

    texts, classes = await _texts(vectors)
    assert classes == {Classification.RESTRICTED}
    assert all("new body" in text for text in texts)


async def test_raising_classification_works():
    service, _, vectors = build()
    await _seed(service, ALICE, Classification.PUBLIC)

    await _seed(service, ALICE, Classification.INTERNAL)

    assert (await _texts(vectors))[1] == {Classification.INTERNAL}


async def test_admin_may_lower_classification():
    service, _, vectors = build()
    await _seed(service, RESTRICTED_USER, Classification.RESTRICTED)

    await _seed(service, ADMIN, Classification.PUBLIC)

    assert (await _texts(vectors))[1] == {Classification.PUBLIC}


async def test_same_doc_id_in_two_tenants_never_conflicts():
    service, _, vectors = build()
    await _seed(service, RESTRICTED_USER, Classification.RESTRICTED)

    await _seed(service, BOB, Classification.PUBLIC)

    assert (await _texts(vectors, "tenant-a"))[1] == {Classification.RESTRICTED}
    assert (await _texts(vectors, "tenant-b"))[1] == {Classification.PUBLIC}


class GatedEmbeddings(HashingEmbeddings):
    """Holds back any batch containing `marker` until `release` is set (works under to_thread)."""

    def __init__(self, marker: str) -> None:
        super().__init__()
        self.marker = marker
        self.reached = threading.Event()
        self.release = threading.Event()

    def embed_documents(self, texts):
        if any(self.marker in text for text in texts):
            self.reached.set()
            assert self.release.wait(timeout=10), "gated embedding was never released"
        return super().embed_documents(texts)


async def test_racing_declassification_cannot_slip_past_the_precheck():
    # Both submits pass the synchronous pre-check (doc absent). The PUBLIC job's embedding is
    # held until the RESTRICTED job has fully stored its document, so the PUBLIC upsert
    # deterministically lands second and only the atomic guard can stop it.
    embeddings = GatedEmbeddings(marker="declassifying body")
    service, jobs, vectors = build(embeddings)
    first = await submit(
        service, RESTRICTED_USER, classification=Classification.RESTRICTED, doc_id="race"
    )
    second = await submit(
        service,
        RESTRICTED_USER,
        classification=Classification.PUBLIC,
        doc_id="race",
        content=b"declassifying body " * 30,
    )
    assert await asyncio.to_thread(embeddings.reached.wait, 10)

    loop = asyncio.get_running_loop()
    deadline = loop.time() + 10
    while (await jobs.get("tenant-a", first.job_id)).status is not JobStatus.COMPLETED:
        assert loop.time() < deadline, "restricted job never completed"
        await asyncio.sleep(0.005)
    embeddings.release.set()
    await service.wait_idle()

    first_job = await jobs.get("tenant-a", first.job_id)
    second_job = await jobs.get("tenant-a", second.job_id)
    assert first_job.status is JobStatus.COMPLETED
    assert second_job.status is JobStatus.FAILED
    assert second_job.error.startswith("DECLASSIFICATION_FORBIDDEN")
    assert (await _texts(vectors))[1] == {Classification.RESTRICTED}


# --- ownership on replace (PHASE2 5.1 default) ---------------------------------------------

DAVE = Identity("tenant-a", "dave", Classification.INTERNAL)


async def test_same_user_may_replace_their_own_document():
    service, _, vectors = build()
    await _seed(service, ALICE, Classification.INTERNAL)

    await _seed(service, ALICE, Classification.INTERNAL, content=b"owner rewrite " * 30)

    assert all("owner rewrite" in text for text in (await _texts(vectors))[0])
    info = await vectors.get_document_unscoped("tenant-a", "doc-1")
    assert info.owner_user_id == "alice"


async def test_non_owner_reader_gets_403_and_nothing_changes():
    service, jobs, vectors = build()
    await _seed(service, ALICE, Classification.INTERNAL)
    before = await _texts(vectors)

    with pytest.raises(DocumentOwnershipError) as raised:
        await submit(service, DAVE, doc_id="doc-1", content=b"takeover " * 30)

    assert raised.value.code == "DOCUMENT_OWNER_REQUIRED"
    assert raised.value.http_status == 403
    assert await _texts(vectors) == before
    assert (await vectors.get_document_unscoped("tenant-a", "doc-1")).owner_user_id == "alice"


async def test_identical_bytes_from_a_second_user_get_their_own_document():
    service, _, vectors = build()
    first = await submit(service, ALICE)
    await service.wait_idle()

    second = await submit(service, DAVE)  # same bytes, but the default id includes the caller
    await service.wait_idle()

    assert second.doc_id != first.doc_id
    assert (await vectors.get_document_unscoped("tenant-a", first.doc_id)).owner_user_id == "alice"
    assert (await vectors.get_document_unscoped("tenant-a", second.doc_id)).owner_user_id == "dave"


async def test_an_explicit_doc_id_still_hits_the_owner_check_for_a_second_user():
    service, _, vectors = build()
    first = await submit(service, ALICE, doc_id="shared")
    await service.wait_idle()

    with pytest.raises(DocumentOwnershipError):
        await submit(service, DAVE, doc_id="shared")

    assert (await vectors.get_document_unscoped("tenant-a", first.doc_id)).owner_user_id == "alice"


async def test_admin_may_replace_another_users_document_and_ownership_is_kept():
    service, _, vectors = build()
    await _seed(service, ALICE, Classification.INTERNAL)

    await _seed(service, ADMIN, Classification.INTERNAL, content=b"admin rewrite " * 30)

    assert all("admin rewrite" in text for text in (await _texts(vectors))[0])
    assert (await vectors.get_document_unscoped("tenant-a", "doc-1")).owner_user_id == "alice"


async def test_racing_non_owner_replace_is_stopped_by_the_atomic_guard():
    # Both submits pass the pre-check (doc absent). Dave's embedding is gated until Alice's job
    # has stored the document, so Dave's upsert lands second and only the guard can stop it.
    embeddings = GatedEmbeddings(marker="dave body")
    service, jobs, vectors = build(embeddings)
    first = await submit(service, ALICE, doc_id="race")
    second = await submit(service, DAVE, doc_id="race", content=b"dave body " * 30)
    assert await asyncio.to_thread(embeddings.reached.wait, 10)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 10
    while (await jobs.get("tenant-a", first.job_id)).status is not JobStatus.COMPLETED:
        assert loop.time() < deadline, "first job never completed"
        await asyncio.sleep(0.005)
    embeddings.release.set()
    await service.wait_idle()

    failed = await jobs.get("tenant-a", second.job_id)
    assert failed.status is JobStatus.FAILED
    assert failed.error.startswith("DOCUMENT_OWNER_REQUIRED")
    assert (await vectors.get_document_unscoped("tenant-a", "race")).owner_user_id == "alice"
    assert all("dave body" not in text for text in (await _texts(vectors))[0])


def test_the_job_error_names_a_failure_kind_only_from_the_closed_set():
    from rag_harness_service.core.exceptions import UpstreamModelError
    from rag_harness_service.services.ingestion import _public_error

    known = UpstreamModelError("embedding call failed: X", details={"kind": "timeout"})
    odd = UpstreamModelError("embedding call failed: X", details={"kind": "see /etc/passwd"})
    missing = UpstreamModelError("embedding call failed: X")

    assert _public_error(known) == "UPSTREAM_MODEL_ERROR: embedding call failed: X (kind=timeout)"
    assert _public_error(odd) == "UPSTREAM_MODEL_ERROR: embedding call failed: X"
    assert _public_error(missing) == "UPSTREAM_MODEL_ERROR: embedding call failed: X"
