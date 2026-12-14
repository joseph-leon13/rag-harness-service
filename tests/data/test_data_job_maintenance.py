"""JobMaintenance over in-memory jobs: startup sweep, heartbeat-before-sweep, clean lifecycle."""

import asyncio
from datetime import UTC, datetime, timedelta

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import IngestJob, JobStatus
from rag_harness_service.repositories.base import INGEST_INTERRUPTED_ERROR
from rag_harness_service.repositories.memory import InMemoryBlobStore, InMemoryJobRepository
from rag_harness_service.services.job_maintenance import JobMaintenance
from tests.data.test_data_ingest_recovery import TEXT, make_upload
from tests.data.test_data_ingest_recovery import build as build_service

T0 = datetime(2026, 1, 1, tzinfo=UTC)


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def make_job(job_id: str, tenant: str = "t1") -> IngestJob:
    return IngestJob(
        job_id=job_id,
        tenant_id=tenant,
        user_id="u",
        doc_id="d",
        source_name="a.txt",
        classification=Classification.PUBLIC,
        status=JobStatus.RUNNING,
        created_at=T0,
        updated_at=T0,
    )


def build(repo, active=(), lease=30.0, beat=0.01) -> JobMaintenance:
    return JobMaintenance(
        jobs=repo, active_jobs=lambda: list(active), lease_seconds=lease, heartbeat_seconds=beat
    )


async def test_startup_sweep_marks_a_stale_job_failed_with_the_interrupted_error():
    clock = Clock()
    repo = InMemoryJobRepository(clock=clock)
    await repo.create(make_job("orphan"))
    clock.advance(60)
    maintenance = build(repo, beat=3600)

    await maintenance.start()
    await maintenance.stop()

    job = await repo.get("t1", "orphan")
    assert (job.status, job.error) == (JobStatus.FAILED, INGEST_INTERRUPTED_ERROR)
    assert INGEST_INTERRUPTED_ERROR.startswith("INGEST_INTERRUPTED: ")


async def test_run_once_heartbeats_own_jobs_before_sweeping_so_they_survive():
    clock = Clock()
    repo = InMemoryJobRepository(clock=clock)
    await repo.create(make_job("mine"))
    await repo.create(make_job("orphan"))
    clock.advance(60)
    maintenance = build(repo, active=[("t1", "mine")])

    assert await maintenance.run_once() == (1, 0, 1)

    assert (await repo.get("t1", "mine")).status is JobStatus.RUNNING
    assert (await repo.get("t1", "orphan")).status is JobStatus.FAILED


async def test_run_once_does_not_sweep_a_job_another_replica_heartbeats():
    clock = Clock()
    repo = InMemoryJobRepository(clock=clock)
    await repo.create(make_job("theirs"))
    clock.advance(60)
    await repo.heartbeat([("t1", "theirs")])  # the other replica's beat
    clock.advance(1)

    assert await build(repo).run_once() == (0, 0, 0)

    assert (await repo.get("t1", "theirs")).status is JobStatus.RUNNING


async def test_run_once_orders_heartbeat_before_sweep():
    calls: list[str] = []

    class Recording(InMemoryJobRepository):
        async def heartbeat(self, keys):
            calls.append("heartbeat")
            return await super().heartbeat(keys)

        async def fail_stale(self, *, lease_seconds):
            calls.append("sweep")
            return await super().fail_stale(lease_seconds=lease_seconds)

    await build(Recording()).run_once()

    assert calls == ["heartbeat", "sweep"]


async def test_the_loop_keeps_heartbeating_active_keys():
    beats: list[list[tuple[str, str]]] = []

    class Recording(InMemoryJobRepository):
        async def heartbeat(self, keys):
            beats.append(list(keys))
            return 0

    maintenance = build(Recording(), active=[("t1", "j1")], beat=0.01)
    await maintenance.start()
    await asyncio.sleep(0.15)
    await maintenance.stop()

    assert len(beats) >= 3  # startup pass plus ticks
    assert all(keys == [("t1", "j1")] for keys in beats)


async def test_stop_is_clean_idempotent_and_halts_the_loop():
    beats = 0

    class Counting(InMemoryJobRepository):
        async def heartbeat(self, keys):
            nonlocal beats
            beats += 1
            return 0

    maintenance = build(Counting(), beat=0.01)
    await maintenance.stop()  # before start: a no-op
    await maintenance.start()
    await maintenance.start()  # second start is a no-op, not a second loop
    await maintenance.stop()
    await maintenance.stop()
    settled = beats
    await asyncio.sleep(0.1)

    assert beats == settled
    assert not [t for t in asyncio.all_tasks() if t.get_name() == "job-maintenance"]


async def test_a_raising_repository_does_not_kill_the_loop_or_the_startup():
    attempts = 0

    class Flaky(InMemoryJobRepository):
        async def fail_stale(self, *, lease_seconds):
            nonlocal attempts
            attempts += 1
            if attempts <= 3:
                raise RuntimeError("database blip")
            return await super().fail_stale(lease_seconds=lease_seconds)

    maintenance = build(Flaky(), beat=0.01)
    await maintenance.start()  # the startup pass raises: logged, not fatal
    await asyncio.sleep(0.15)
    task = maintenance._task
    await maintenance.stop()

    assert attempts > 3
    assert task is not None and task.cancelled()


async def test_the_loop_tick_logs_the_failure(caplog):
    class Broken(InMemoryJobRepository):
        async def heartbeat(self, keys):
            raise RuntimeError("down")

    maintenance = build(Broken(), beat=3600)
    await maintenance.start()
    await maintenance.stop()

    assert any("job maintenance pass failed" in record.message for record in caplog.records)


async def test_run_once_propagates_errors_to_direct_callers():
    class Broken(InMemoryJobRepository):
        async def heartbeat(self, keys):
            raise RuntimeError("down")

    try:
        await build(Broken()).run_once()
    except RuntimeError as exc:
        assert str(exc) == "down"
    else:
        raise AssertionError("run_once must not swallow errors")


async def test_swept_jobs_are_not_resurrected_by_later_passes():
    clock = Clock()
    repo = InMemoryJobRepository(clock=clock)
    await repo.create(make_job("orphan"))
    clock.advance(60)
    maintenance = build(repo, active=[("t1", "orphan")])

    await build(repo).run_once()
    assert await maintenance.run_once() == (0, 0, 0)

    assert (await repo.get("t1", "orphan")).status is JobStatus.FAILED


async def test_run_once_passes_its_limits_through_to_claim_stale():
    calls: list[dict] = []

    class Recording(InMemoryJobRepository):
        async def claim_stale(self, *, lease_seconds, max_recoveries, limit):
            calls.append(
                {"lease_seconds": lease_seconds, "max_recoveries": max_recoveries, "limit": limit}
            )
            return []

    async def resume(keys):
        return len(keys)

    maintenance = JobMaintenance(
        jobs=Recording(),
        active_jobs=lambda: [],
        lease_seconds=45.0,
        heartbeat_seconds=3600.0,
        resume=resume,
        max_recoveries=3,
        recovery_batch=7,
    )

    await maintenance.run_once()

    assert calls == [{"lease_seconds": 45.0, "max_recoveries": 3, "limit": 7}]


async def test_recovery_batch_one_claims_and_completes_without_failing():
    clock = Clock()
    blobs = InMemoryBlobStore()
    jobs = InMemoryJobRepository(clock=clock, uploads=blobs)
    for jid in ("j1", "j2", "j3"):
        await jobs.create(make_job(jid))
        await blobs.put(make_upload(jid, tenant="t1", content=TEXT))
    clock.advance(60)

    service, _, _, _ = build_service(jobs=jobs, blobs=blobs)
    maintenance = JobMaintenance(
        jobs=jobs,
        active_jobs=lambda: [],
        resume=service.resume,
        lease_seconds=30.0,
        heartbeat_seconds=3600.0,
        max_recoveries=2,
        recovery_batch=1,
    )

    # A pass that fills the batch claims exactly one job and fails nothing.
    assert await maintenance.run_once() == (0, 1, 0)
    statuses = [await jobs.get("t1", jid) for jid in ("j1", "j2", "j3")]
    assert all(job.status is not JobStatus.FAILED for job in statuses)

    for _ in range(6):
        await service.wait_idle()
        statuses = [await jobs.get("t1", jid) for jid in ("j1", "j2", "j3")]
        if all(job.status is JobStatus.COMPLETED for job in statuses):
            break
        clock.advance(60)
        await maintenance.run_once()
    else:
        raise AssertionError("jobs never all completed")

    for jid in ("j1", "j2", "j3"):
        assert (await jobs.get("t1", jid)).status is JobStatus.COMPLETED
        assert await blobs.get("t1", jid) is None


async def test_a_short_claim_did_sweep_the_upload_less_stale_job():
    clock = Clock()
    blobs = InMemoryBlobStore()
    jobs = InMemoryJobRepository(clock=clock, uploads=blobs)
    await jobs.create(make_job("noload"))
    await jobs.create(make_job("loaded"))
    await blobs.put(make_upload("loaded", tenant="t1", content=TEXT))
    clock.advance(60)

    service, _, _, _ = build_service(jobs=jobs, blobs=blobs)
    maintenance = JobMaintenance(
        jobs=jobs,
        active_jobs=lambda: [],
        resume=service.resume,
        lease_seconds=30.0,
        heartbeat_seconds=3600.0,
        max_recoveries=2,
        recovery_batch=5,
    )

    assert await maintenance.run_once() == (0, 1, 1)
    failed = await jobs.get("t1", "noload")
    assert failed.status is JobStatus.FAILED
    assert failed.error == INGEST_INTERRUPTED_ERROR
    assert (await jobs.get("t1", "loaded")).status is not JobStatus.FAILED


async def test_a_job_that_turns_stale_during_the_resume_is_not_swept():
    """B's lease crosses the threshold while A is being resumed: the sweep in that same pass must
    leave B (bytes and budget intact) for the next claim instead of failing it."""
    clock = Clock()
    blobs = InMemoryBlobStore()
    jobs = InMemoryJobRepository(clock=clock, uploads=blobs)
    await jobs.create(make_job("a"))
    await blobs.put(make_upload("a", tenant="t1", content=TEXT))
    clock.advance(20)
    await jobs.create(make_job("b"))
    await blobs.put(make_upload("b", tenant="t1", content=TEXT))
    clock.advance(15)  # a is 35 s stale (claimable), b only 15 s

    service, _, _, _ = build_service(jobs=jobs, blobs=blobs)

    async def slow_resume(keys):
        clock.advance(20)  # the resume pass takes long enough for b to cross the 30 s lease
        return await service.resume(keys)

    maintenance = JobMaintenance(
        jobs=jobs,
        active_jobs=lambda: [],
        resume=slow_resume,
        lease_seconds=30.0,
        heartbeat_seconds=3600.0,
        max_recoveries=2,
        recovery_batch=5,
    )

    assert await maintenance.run_once() == (0, 1, 0)
    b = await jobs.get("t1", "b")
    assert b.status is not JobStatus.FAILED
    assert await blobs.get("t1", "b") is not None

    await service.wait_idle()
    assert await maintenance.run_once() == (0, 1, 0)  # the next pass claims b
    await service.wait_idle()
    assert (await jobs.get("t1", "b")).status is JobStatus.COMPLETED
