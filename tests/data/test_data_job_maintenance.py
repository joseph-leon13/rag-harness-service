"""JobMaintenance over in-memory jobs: startup sweep, heartbeat-before-sweep, clean lifecycle."""

import asyncio
from datetime import UTC, datetime, timedelta

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import IngestJob, JobStatus
from rag_harness_service.repositories.base import INGEST_INTERRUPTED_ERROR
from rag_harness_service.repositories.memory import InMemoryJobRepository
from rag_harness_service.services.job_maintenance import JobMaintenance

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

    assert await maintenance.run_once() == (1, 1)

    assert (await repo.get("t1", "mine")).status is JobStatus.RUNNING
    assert (await repo.get("t1", "orphan")).status is JobStatus.FAILED


async def test_run_once_does_not_sweep_a_job_another_replica_heartbeats():
    clock = Clock()
    repo = InMemoryJobRepository(clock=clock)
    await repo.create(make_job("theirs"))
    clock.advance(60)
    await repo.heartbeat([("t1", "theirs")])  # the other replica's beat
    clock.advance(1)

    assert await build(repo).run_once() == (0, 0)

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
    assert await maintenance.run_once() == (0, 0)

    assert (await repo.get("t1", "orphan")).status is JobStatus.FAILED
