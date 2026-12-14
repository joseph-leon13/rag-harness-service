"""InMemoryBlobStore and the job repository's claim_stale / upload-sweep behavior (no database)."""

import hashlib
from datetime import UTC, datetime, timedelta

import pytest

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.core.text import UnstorableTextError
from rag_harness_service.models.domain import IngestJob, JobStatus, StoredUpload
from rag_harness_service.repositories.memory import InMemoryBlobStore, InMemoryJobRepository

T0 = datetime(2026, 1, 1, tzinfo=UTC)


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def make_job(
    tenant: str = "t1", job_id: str = "j1", status: JobStatus = JobStatus.RUNNING
) -> IngestJob:
    return IngestJob(
        job_id=job_id,
        tenant_id=tenant,
        user_id="u",
        doc_id="d",
        source_name="a.txt",
        classification=Classification.PUBLIC,
        status=status,
        created_at=T0,
        updated_at=T0,
    )


def make_upload(tenant: str = "t1", job_id: str = "j1", content: bytes = b"bytes") -> StoredUpload:
    return StoredUpload(
        tenant_id=tenant,
        job_id=job_id,
        content=content,
        content_type="text/plain",
        content_sha256=hashlib.sha256(content).hexdigest(),
        submitter_clearance=Classification.INTERNAL,
        submitter_roles=frozenset({"writer"}),
    )


def build(*, clock: Clock | None = None) -> tuple[InMemoryBlobStore, InMemoryJobRepository]:
    blobs = InMemoryBlobStore()
    jobs = InMemoryJobRepository(clock=clock, uploads=blobs)
    return blobs, jobs


# --- the store round trip ---


async def test_put_get_delete_round_trip() -> None:
    blobs, _ = build()

    await blobs.put(make_upload())
    stored = await blobs.get("t1", "j1")

    assert stored is not None and stored.content == b"bytes"
    assert stored.submitter_roles == frozenset({"writer"})
    assert await blobs.delete("t1", "j1") is True
    assert await blobs.get("t1", "j1") is None
    assert await blobs.delete("t1", "j1") is False


async def test_put_twice_is_a_value_error() -> None:
    blobs, _ = build()

    await blobs.put(make_upload())

    with pytest.raises(ValueError):
        await blobs.put(make_upload())


async def test_nul_in_content_type_is_refused() -> None:
    blobs, _ = build()
    upload = StoredUpload(
        tenant_id="t1",
        job_id="j1",
        content=b"x",
        content_type="bad\x00type",
        content_sha256=hashlib.sha256(b"x").hexdigest(),
        submitter_clearance=Classification.INTERNAL,
        submitter_roles=frozenset({"writer"}),
    )

    with pytest.raises(UnstorableTextError):
        await blobs.put(upload)


async def test_nul_in_roles_is_refused() -> None:
    blobs, _ = build()

    upload = StoredUpload(
        tenant_id="t1",
        job_id="j1",
        content=b"x",
        content_type="text/plain",
        content_sha256=hashlib.sha256(b"x").hexdigest(),
        submitter_clearance=Classification.INTERNAL,
        submitter_roles=frozenset({"bad\x00role"}),
    )
    with pytest.raises(UnstorableTextError):
        await blobs.put(upload)


# --- claim_stale over the shared job repository ---


async def test_claim_stale_claims_only_stale_jobs_with_an_upload() -> None:
    clock = Clock()
    blobs, jobs = build(clock=clock)
    await jobs.create(make_job(job_id="with-upload"))
    await jobs.create(make_job(job_id="without-upload"))
    await blobs.put(make_upload(job_id="with-upload"))
    clock.advance(60)

    claimed = await jobs.claim_stale(lease_seconds=30, max_recoveries=2, limit=10)

    assert claimed == [("t1", "with-upload")]
    assert (await jobs.get("t1", "with-upload")).status is JobStatus.QUEUED
    assert (await jobs.get("t1", "without-upload")).status is JobStatus.RUNNING  # left for sweep


async def test_claim_without_an_upload_is_left_for_the_sweep() -> None:
    clock = Clock()
    blobs, jobs = build(clock=clock)
    await jobs.create(make_job(job_id="orphan"))
    clock.advance(60)

    assert await jobs.claim_stale(lease_seconds=30, max_recoveries=2, limit=10) == []
    assert await jobs.fail_stale(lease_seconds=30) == 1
    assert (await jobs.get("t1", "orphan")).status is JobStatus.FAILED


async def test_recovery_count_increments_and_stops_at_the_max() -> None:
    clock = Clock()
    blobs, jobs = build(clock=clock)
    await jobs.create(make_job(job_id="j1"))
    await blobs.put(make_upload(job_id="j1"))
    clock.advance(60)

    assert await jobs.claim_stale(lease_seconds=30, max_recoveries=2, limit=10) == [("t1", "j1")]
    assert (await blobs.get("t1", "j1")).recovery_count == 1

    clock.advance(60)  # make it stale again
    assert await jobs.claim_stale(lease_seconds=30, max_recoveries=2, limit=10) == [("t1", "j1")]
    assert (await blobs.get("t1", "j1")).recovery_count == 2

    clock.advance(60)  # exhausted: recovery_count == max, so no longer claimable
    assert await jobs.claim_stale(lease_seconds=30, max_recoveries=2, limit=10) == []

    # the exhausted job is then failed by the sweep, which also deletes its upload
    assert await jobs.fail_stale(lease_seconds=30) == 1
    assert (await jobs.get("t1", "j1")).status is JobStatus.FAILED
    assert await blobs.get("t1", "j1") is None


async def test_recovery_clamps_max_to_one() -> None:
    clock = Clock()
    blobs, jobs = build(clock=clock)
    await jobs.create(make_job(job_id="j1"))
    await blobs.put(make_upload(job_id="j1"))
    clock.advance(60)

    # max 0 -> 1, so one recovery is allowed, then the job is exhausted.
    assert await jobs.claim_stale(lease_seconds=30, max_recoveries=0, limit=10) == [("t1", "j1")]
    clock.advance(60)
    assert await jobs.claim_stale(lease_seconds=30, max_recoveries=0, limit=10) == []


async def test_recovery_clamps_max_to_ten() -> None:
    clock = Clock()
    blobs, jobs = build(clock=clock)
    await jobs.create(make_job(job_id="j1"))
    await blobs.put(make_upload(job_id="j1"))
    clock.advance(60)

    # max 99 -> 10: eleven claims exhaust at the clamped cap, the twelfth is refused.
    for _ in range(10):
        assert await jobs.claim_stale(lease_seconds=30, max_recoveries=99, limit=10) == [
            ("t1", "j1")
        ]
        clock.advance(60)
    assert await jobs.claim_stale(lease_seconds=30, max_recoveries=99, limit=10) == []
    assert (await blobs.get("t1", "j1")).recovery_count == 10


@pytest.mark.parametrize("lease_seconds", [0, -5, -1e9, float("nan")])
async def test_claim_floors_the_lease_identically(lease_seconds) -> None:
    """A 0, negative or NaN lease must not claim a live job: the lease is floored at 30 s."""
    clock = Clock()
    blobs, jobs = build(clock=clock)
    await jobs.create(make_job(job_id="fresh"))
    await blobs.put(make_upload(job_id="fresh"))
    clock.advance(10)  # younger than the 30 s floor

    assert await jobs.claim_stale(lease_seconds=lease_seconds, max_recoveries=2, limit=10) == []

    clock.advance(30)  # now past the floor

    assert await jobs.claim_stale(lease_seconds=lease_seconds, max_recoveries=2, limit=10) == [
        ("t1", "fresh")
    ]


async def test_claim_limit_and_oldest_first() -> None:
    clock = Clock()
    blobs, jobs = build(clock=clock)
    await jobs.create(make_job(job_id="new"))
    await jobs.create(make_job(job_id="old"))
    await blobs.put(make_upload(job_id="new"))
    await blobs.put(make_upload(job_id="old"))
    clock.advance(60)  # both stale; "new" created after "old", so "old" has the older lease
    # age "old" an extra 60 s so it is staler than "new"
    jobs._leases[("t1", "old")] -= timedelta(seconds=60)

    claimed = await jobs.claim_stale(lease_seconds=30, max_recoveries=2, limit=1)

    assert claimed == [("t1", "old")]  # oldest lease first, capped at the limit


async def test_claim_clamps_limit_to_at_least_one() -> None:
    clock = Clock()
    blobs, jobs = build(clock=clock)
    await jobs.create(make_job(job_id="j1"))
    await blobs.put(make_upload(job_id="j1"))
    clock.advance(60)

    # limit 0 clamps to 1, so a stale job is still claimed.
    assert await jobs.claim_stale(lease_seconds=30, max_recoveries=2, limit=0) == [("t1", "j1")]


async def test_claimed_job_survives_an_immediate_sweep() -> None:
    clock = Clock()
    blobs, jobs = build(clock=clock)
    await jobs.create(make_job(job_id="j1"))
    await blobs.put(make_upload(job_id="j1"))
    clock.advance(60)

    assert await jobs.claim_stale(lease_seconds=30, max_recoveries=2, limit=10) == [("t1", "j1")]
    # claim refreshes the lease, so the sweep does not fail it right after
    assert await jobs.fail_stale(lease_seconds=30) == 0
    assert (await jobs.get("t1", "j1")).status is JobStatus.QUEUED


async def test_fail_stale_deletes_uploads_of_terminal_jobs() -> None:
    clock = Clock()
    blobs, jobs = build(clock=clock)
    await jobs.create(make_job(job_id="failed"))
    await jobs.update("t1", "failed", status=JobStatus.FAILED, error="x")
    await jobs.create(make_job(job_id="done"))
    await jobs.update("t1", "done", status=JobStatus.COMPLETED)
    await jobs.create(make_job(job_id="active"))
    await blobs.put(make_upload(job_id="failed"))
    await blobs.put(make_upload(job_id="done"))
    await blobs.put(make_upload(job_id="active"))

    await jobs.fail_stale(lease_seconds=30)

    assert await blobs.get("t1", "failed") is None
    assert await blobs.get("t1", "done") is None
    assert await blobs.get("t1", "active") is not None


async def test_claim_clears_the_error_and_requeues() -> None:
    clock = Clock()
    blobs, jobs = build(clock=clock)
    await jobs.create(make_job(job_id="j1"))
    await blobs.put(make_upload(job_id="j1"))
    await jobs.update("t1", "j1", status=JobStatus.RUNNING, error="transient upstream failure")
    clock.advance(60)

    assert await jobs.claim_stale(lease_seconds=30, max_recoveries=2, limit=10) == [("t1", "j1")]

    job = await jobs.get("t1", "j1")
    assert (job.status, job.error) == (JobStatus.QUEUED, None)


async def test_claim_clamps_limit_to_at_most_one_hundred() -> None:
    clock = Clock()
    blobs, jobs = build(clock=clock)
    for i in range(120):
        await jobs.create(make_job(job_id=f"j{i:03d}"))
        await blobs.put(make_upload(job_id=f"j{i:03d}"))
    clock.advance(60)

    claimed = await jobs.claim_stale(lease_seconds=30, max_recoveries=2, limit=1000)

    assert len(claimed) == 100


async def test_a_lease_exactly_at_the_cutoff_is_stale() -> None:
    """Same boundary as the SQL (`lease_at <= now() - lease`)."""
    clock = Clock()
    blobs, jobs = build(clock=clock)
    await jobs.create(make_job(job_id="j1"))
    await blobs.put(make_upload(job_id="j1"))
    clock.advance(30)

    assert await jobs.claim_stale(lease_seconds=30, max_recoveries=2, limit=10) == [("t1", "j1")]
