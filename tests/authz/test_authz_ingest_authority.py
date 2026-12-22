"""A resumed ingest job runs under the authority it was accepted with, and only until that expires.

The stored upload carries the submitter's attributes and the expiry of the token it was accepted
under. A resume at or past that instant is refused with a fixed error and the bytes are dropped; a
resume before it rebuilds the submitter's identity, attributes included, so the replace policy sees
the same caller as at submit time.
"""

import hashlib
from datetime import UTC, datetime, timedelta

import pytest

from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.models.domain import ChunkRecord, IngestJob, JobStatus, StoredUpload
from rag_harness_service.repositories.memory import (
    InMemoryBlobStore,
    InMemoryJobRepository,
    InMemoryVectorRepository,
)
from rag_harness_service.services.ingestion import (
    INGEST_AUTHORITY_EXPIRED_ERROR,
    IngestionService,
)
from tests.authzhelpers import default_engine
from tests.fakes import FakeModelProvider, HashingEmbeddings, make_settings

INTERNAL = Classification.INTERNAL
NOW = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
CONTENT = b"retention policy keeps invoices for seven years " * 8


class Breaker:
    def seconds_until_probe(self) -> float:
        return 0.0

    async def call(self, fn):
        return await fn()


class Breakers:
    def get(self, name):
        return Breaker()


class Rig:
    def __init__(self, now: datetime = NOW) -> None:
        self.now = now
        self.blobs = InMemoryBlobStore()
        self.jobs = InMemoryJobRepository(uploads=self.blobs)
        self.vectors = InMemoryVectorRepository(jobs=self.jobs)
        self.service = IngestionService(
            policy=default_engine(),
            settings=make_settings(chunk_size=200, chunk_overlap=20),
            vectors=self.vectors,
            jobs=self.jobs,
            blobs=self.blobs,
            models=FakeModelProvider(embeddings=HashingEmbeddings()),
            breakers=Breakers(),
            clock=lambda: self.now,
        )

    async def queue(
        self,
        job_id: str = "job-1",
        *,
        expires_at: datetime | None,
        submitter: dict | None = None,
        department: str | None = None,
    ) -> None:
        """What a crashed submit leaves behind: a queued job and its stored upload."""
        job = IngestJob(
            job_id=job_id,
            tenant_id="tenant-a",
            user_id="alice",
            doc_id="doc-1",
            source_name="a.txt",
            classification=INTERNAL,
            status=JobStatus.QUEUED,
            created_at=NOW,
            updated_at=NOW,
            department=department,
        )
        await self.jobs.create(job)
        await self.blobs.put(
            StoredUpload(
                tenant_id="tenant-a",
                job_id=job_id,
                content=CONTENT,
                content_type="text/plain",
                content_sha256=hashlib.sha256(CONTENT).hexdigest(),
                submitter_clearance=INTERNAL,
                submitter_roles=frozenset(),
                department=department,
                authority_expires_at=expires_at,
                **(submitter or {}),
            )
        )

    async def resume(self, job_id: str = "job-1") -> int:
        started = await self.service.resume([("tenant-a", job_id)])
        await self.service.wait_idle()
        return started


async def test_a_resume_before_the_token_expiry_runs_the_job() -> None:
    rig = Rig()
    await rig.queue(expires_at=NOW + timedelta(seconds=1))

    assert await rig.resume() == 1

    assert (await rig.jobs.get("tenant-a", "job-1")).status is JobStatus.COMPLETED
    assert await rig.vectors.get_document_unscoped("tenant-a", "doc-1") is not None


@pytest.mark.parametrize("past", [timedelta(0), timedelta(seconds=1), timedelta(days=30)])
async def test_a_resume_at_or_after_the_token_expiry_is_refused_and_the_bytes_dropped(
    past: timedelta,
) -> None:
    rig = Rig()
    await rig.queue(expires_at=NOW - past)

    assert await rig.resume() == 0

    job = await rig.jobs.get("tenant-a", "job-1")
    assert job.status is JobStatus.FAILED
    assert job.error == INGEST_AUTHORITY_EXPIRED_ERROR
    assert await rig.blobs.get("tenant-a", "job-1") is None  # the bytes are gone
    assert await rig.vectors.get_document_unscoped("tenant-a", "doc-1") is None  # nothing indexed


async def test_the_refusal_text_is_fixed_and_carries_nothing_of_the_upload() -> None:
    assert INGEST_AUTHORITY_EXPIRED_ERROR.startswith("INGEST_AUTHORITY_EXPIRED: ")
    assert "alice" not in INGEST_AUTHORITY_EXPIRED_ERROR


async def test_an_upload_with_no_recorded_expiry_still_resumes() -> None:
    rig = Rig()
    await rig.queue(expires_at=None)  # a row stored before the expiry was recorded

    assert await rig.resume() == 1


async def _existing_finance_document(rig: Rig) -> None:
    await rig.vectors.upsert_document(
        "tenant-a",
        "doc-1",
        [
            ChunkRecord(
                tenant_id="tenant-a",
                doc_id="doc-1",
                chunk_id="doc-1#00000",
                text="old",
                embedding=(1.0, 0.0),
                classification=INTERNAL,
                embedding_model="m",
                department="finance",
            )
        ],
        owner_user_id="alice",
        source_name="old.txt",
    )


async def test_a_resumed_job_is_guarded_with_the_submitters_attributes() -> None:
    """Replacing a finance document works only for a caller who can read it: the snapshot has to
    carry the submitter's departments, or the resume would see a hidden row and refuse."""
    held = Rig()
    await _existing_finance_document(held)
    await held.queue(
        expires_at=NOW + timedelta(hours=1),
        submitter={"submitter_departments": frozenset({"finance"})},
        department="finance",
    )
    assert await held.resume() == 1
    assert (await held.jobs.get("tenant-a", "job-1")).status is JobStatus.COMPLETED

    lost = Rig()
    await _existing_finance_document(lost)
    await lost.queue(expires_at=NOW + timedelta(hours=1), department=None)
    await lost.resume()
    job = await lost.jobs.get("tenant-a", "job-1")
    assert job.status is JobStatus.FAILED
    assert job.error.startswith("CONFLICT")


async def test_submit_records_the_submitters_attributes_and_the_token_expiry() -> None:
    rig = Rig()
    seen: list[StoredUpload] = []
    real_put = rig.blobs.put

    async def spy(upload: StoredUpload) -> None:
        seen.append(upload)
        await real_put(upload)

    rig.blobs.put = spy  # type: ignore[method-assign]
    identity = Identity(
        "tenant-a",
        "alice",
        INTERNAL,
        departments=frozenset({"finance"}),
        regions=frozenset({"eu"}),
        tags=frozenset({"legal-hold"}),
        expires_at=NOW + timedelta(minutes=5),
    )

    await rig.service.submit(
        identity,
        filename="a.txt",
        content=CONTENT,
        classification=INTERNAL,
        department="finance",
        tags=["legal-hold"],
    )
    await rig.service.wait_idle()

    (upload,) = seen
    assert upload.submitter_departments == frozenset({"finance"})
    assert upload.submitter_regions == frozenset({"eu"})
    assert upload.submitter_tags == frozenset({"legal-hold"})
    assert upload.authority_expires_at == NOW + timedelta(minutes=5)
    assert (upload.department, upload.region, upload.tags) == (
        "finance",
        None,
        frozenset({"legal-hold"}),
    )
