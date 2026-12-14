"""Jobs contract: identical behavior on the in-memory reference and Postgres (as rag_app / RLS)."""

import asyncio
import dataclasses
from datetime import UTC, datetime

import pytest

from rag_harness_service.core.exceptions import IngestCapacityError, JobNotFoundError
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import IngestJob, JobStatus
from rag_harness_service.repositories.base import (
    INGEST_INTERRUPTED_ERROR,
    MIN_STALE_LEASE_SECONDS,
)
from rag_harness_service.services.job_maintenance import JobMaintenance

T0 = datetime(2026, 1, 1, tzinfo=UTC)


def make_job(tenant="t1", job_id="j1", status=JobStatus.QUEUED) -> IngestJob:
    return IngestJob(
        job_id=job_id,
        tenant_id=tenant,
        user_id="u",
        doc_id="d",
        source_name="a.txt",
        classification=Classification.CONFIDENTIAL,
        status=status,
        created_at=T0,
        updated_at=T0,
    )


async def test_create_then_get_round_trips_every_field(repos):
    job = make_job()
    await repos.jobs.create(job)

    assert await repos.jobs.get("t1", "j1") == job
    assert await repos.jobs.get("t1", "missing") is None


async def test_get_is_tenant_scoped(repos):
    await repos.jobs.create(make_job("t1", "j1"))

    assert await repos.jobs.get("t2", "j1") is None


async def test_same_job_id_in_two_tenants_is_independent(repos):
    await repos.jobs.create(make_job("t1", "same"))
    await repos.jobs.create(make_job("t2", "same"))
    await repos.jobs.update("t1", "same", status=JobStatus.RUNNING)

    assert (await repos.jobs.get("t1", "same")).status is JobStatus.RUNNING
    assert (await repos.jobs.get("t2", "same")).status is JobStatus.QUEUED


async def test_duplicate_job_is_a_value_error_and_keeps_the_first(repos):
    first = make_job()
    await repos.jobs.create(first)

    with pytest.raises(ValueError):
        await repos.jobs.create(dataclasses.replace(first, source_name="other.txt"))

    assert (await repos.jobs.get("t1", "j1")).source_name == "a.txt"


async def test_duplicate_at_the_cap_is_still_a_value_error(repos):
    await repos.jobs.create(make_job(job_id="a"), max_active_per_tenant=1)

    with pytest.raises(ValueError):
        await repos.jobs.create(make_job(job_id="a"), max_active_per_tenant=1)


async def test_cap_refuses_with_capacity_error_and_creates_nothing(repos):
    await repos.jobs.create(make_job(job_id="a"), max_active_per_tenant=2)
    await repos.jobs.create(make_job(job_id="b"), max_active_per_tenant=2)

    with pytest.raises(IngestCapacityError) as raised:
        await repos.jobs.create(make_job(job_id="c"), max_active_per_tenant=2)

    assert raised.value.http_status == 429
    assert raised.value.details == {"max_active": 2}
    assert await repos.jobs.get("t1", "c") is None
    assert await repos.jobs.count_active("t1") == 2


async def test_cap_counts_only_queued_and_running_jobs_of_that_tenant(repos):
    await repos.jobs.create(make_job(job_id="done"))
    await repos.jobs.update("t1", "done", status=JobStatus.COMPLETED)
    await repos.jobs.create(make_job(job_id="bad"))
    await repos.jobs.update("t1", "bad", status=JobStatus.FAILED, error="x")
    await repos.jobs.create(make_job(tenant="t2", job_id="other"))
    await repos.jobs.create(make_job(job_id="running"))
    await repos.jobs.update("t1", "running", status=JobStatus.RUNNING)

    await repos.jobs.create(make_job(job_id="new"), max_active_per_tenant=2)

    assert await repos.jobs.count_active("t1") == 2
    assert await repos.jobs.count_active("t2") == 1
    assert await repos.jobs.count_active("nobody") == 0


async def test_cap_is_atomic_under_gather(repos):
    results = await asyncio.gather(
        *(repos.jobs.create(make_job(job_id=f"j{i}"), max_active_per_tenant=3) for i in range(10)),
        return_exceptions=True,
    )

    assert sum(result is None for result in results) == 3
    assert sum(isinstance(result, IngestCapacityError) for result in results) == 7
    assert await repos.jobs.count_active("t1") == 3


async def test_cap_of_one_tenant_does_not_block_another_tenant(repos):
    await repos.jobs.create(make_job("t1", "a"), max_active_per_tenant=1)

    await repos.jobs.create(make_job("t2", "a"), max_active_per_tenant=1)

    assert await repos.jobs.count_active("t2") == 1


async def test_without_a_cap_create_is_unbounded(repos):
    for index in range(12):
        await repos.jobs.create(make_job(job_id=f"j{index}"))

    assert await repos.jobs.count_active("t1") == 12


async def test_update_missing_job_raises_not_found_and_other_tenants_cannot_update(repos):
    await repos.jobs.create(make_job())

    with pytest.raises(JobNotFoundError):
        await repos.jobs.update("t2", "j1", status=JobStatus.RUNNING)
    with pytest.raises(JobNotFoundError):
        await repos.jobs.update("t1", "missing", status=JobStatus.RUNNING)

    assert (await repos.jobs.get("t1", "j1")).status is JobStatus.QUEUED


async def test_update_overwrites_error_keeps_chunk_count_and_refreshes_updated_at(repos):
    await repos.jobs.create(make_job())
    await repos.jobs.update("t1", "j1", status=JobStatus.RUNNING, error="boom", chunk_count=7)

    updated = await repos.jobs.update("t1", "j1", status=JobStatus.COMPLETED)

    assert (updated.error, updated.chunk_count, updated.status) == (None, 7, JobStatus.COMPLETED)
    assert updated.updated_at > T0
    assert await repos.jobs.get("t1", "j1") == updated


async def test_failure_text_round_trips_as_code_colon_message(repos):
    await repos.jobs.create(make_job())

    failed = await repos.jobs.update(
        "t1", "j1", status=JobStatus.FAILED, error="EmbeddingError: gateway said 'no'"
    )

    assert failed.error == "EmbeddingError: gateway said 'no'"


# --- lease, heartbeat, sweep --------------------------------------------------------------------


async def test_fail_stale_fails_every_active_job_across_tenants_and_spares_finished_ones(repos):
    await repos.jobs.create(make_job("t1", "queued"))
    await repos.jobs.create(make_job("t2", "running"))
    await repos.jobs.update("t2", "running", status=JobStatus.RUNNING)
    await repos.jobs.create(make_job("t1", "done"))
    await repos.jobs.update("t1", "done", status=JobStatus.COMPLETED)
    for tenant, job_id in (("t1", "queued"), ("t2", "running"), ("t1", "done")):
        repos.age_job_lease(tenant, job_id, 3600)

    failed = await repos.jobs.fail_stale(lease_seconds=300)

    assert failed == 2
    for tenant, job_id in (("t1", "queued"), ("t2", "running")):
        job = await repos.jobs.get(tenant, job_id)
        assert (job.status, job.error) == (JobStatus.FAILED, INGEST_INTERRUPTED_ERROR)
    assert (await repos.jobs.get("t1", "done")).status is JobStatus.COMPLETED
    assert await repos.jobs.fail_stale(lease_seconds=300) == 0


async def test_fail_stale_leaves_fresh_leases_alone(repos):
    await repos.jobs.create(make_job())

    assert await repos.jobs.fail_stale(lease_seconds=3600) == 0
    assert (await repos.jobs.get("t1", "j1")).status is JobStatus.QUEUED


@pytest.mark.parametrize("lease_seconds", [0, -5, -1e9, float("nan")])
async def test_fail_stale_floors_the_lease_identically_on_both_backends(repos, lease_seconds):
    """A 0, negative or NaN lease must not fail a live job: the lease is floored at 30 s."""
    await repos.jobs.create(make_job())
    repos.age_job_lease("t1", "j1", MIN_STALE_LEASE_SECONDS - 5)

    assert await repos.jobs.fail_stale(lease_seconds=lease_seconds) == 0
    assert (await repos.jobs.get("t1", "j1")).status is JobStatus.QUEUED

    repos.age_job_lease("t1", "j1", 10)  # now past the floor

    assert await repos.jobs.fail_stale(lease_seconds=lease_seconds) == 1
    assert (await repos.jobs.get("t1", "j1")).error == INGEST_INTERRUPTED_ERROR


async def test_heartbeat_before_the_sweep_keeps_one_job_alive_and_the_other_fails(repos):
    await repos.jobs.create(make_job(job_id="beating"))
    await repos.jobs.create(make_job(job_id="silent"))
    repos.age_job_lease("t1", "beating", 120)
    repos.age_job_lease("t1", "silent", 120)

    assert await repos.jobs.heartbeat([("t1", "beating")]) == 1
    assert await repos.jobs.fail_stale(lease_seconds=60) == 1

    assert (await repos.jobs.get("t1", "beating")).status is JobStatus.QUEUED
    assert (await repos.jobs.get("t1", "silent")).status is JobStatus.FAILED


async def test_update_refreshes_the_lease(repos):
    await repos.jobs.create(make_job())
    repos.age_job_lease("t1", "j1", 120)
    await repos.jobs.update("t1", "j1", status=JobStatus.RUNNING)

    assert await repos.jobs.fail_stale(lease_seconds=60) == 0


async def test_heartbeat_spans_tenants(repos):
    await repos.jobs.create(make_job("t1", "a"))
    await repos.jobs.create(make_job("t2", "b"))

    assert await repos.jobs.heartbeat([("t1", "a"), ("t2", "b")]) == 2


async def test_heartbeat_ignores_finished_missing_and_foreign_keys_and_does_not_revive(repos):
    await repos.jobs.create(make_job(job_id="done"))
    await repos.jobs.update("t1", "done", status=JobStatus.COMPLETED)
    await repos.jobs.create(make_job(job_id="failed"))
    await repos.jobs.update("t1", "failed", status=JobStatus.FAILED, error="x")

    refreshed = await repos.jobs.heartbeat(
        [("t1", "done"), ("t1", "failed"), ("t1", "missing"), ("t9", "done")]
    )

    assert refreshed == 0
    assert (await repos.jobs.get("t1", "done")).status is JobStatus.COMPLETED
    assert (await repos.jobs.get("t1", "failed")).status is JobStatus.FAILED
    assert await repos.jobs.heartbeat([]) == 0


async def test_swept_job_stays_failed_after_a_late_heartbeat(repos):
    await repos.jobs.create(make_job())
    repos.age_job_lease("t1", "j1", 120)
    await repos.jobs.fail_stale(lease_seconds=60)

    assert await repos.jobs.heartbeat([("t1", "j1")]) == 0
    assert (await repos.jobs.get("t1", "j1")).status is JobStatus.FAILED


async def test_maintenance_pass_spares_own_and_replica_jobs_and_fails_orphans(repos):
    await repos.jobs.create(make_job(job_id="mine"))
    await repos.jobs.create(make_job(job_id="theirs"))
    await repos.jobs.create(make_job(job_id="orphan"))
    for job_id in ("mine", "theirs", "orphan"):
        repos.age_job_lease("t1", job_id, 120)
    await repos.jobs.heartbeat([("t1", "theirs")])  # another live replica's beat
    maintenance = JobMaintenance(
        jobs=repos.jobs,
        active_jobs=lambda: [("t1", "mine")],
        lease_seconds=60,
        heartbeat_seconds=30,
    )

    assert await maintenance.run_once() == (
        1,
        0,
        1,
    )  # (heartbeats, claimed, failed): no resume wired

    assert (await repos.jobs.get("t1", "mine")).status is JobStatus.QUEUED
    assert (await repos.jobs.get("t1", "theirs")).status is JobStatus.QUEUED
    orphan = await repos.jobs.get("t1", "orphan")
    assert (orphan.status, orphan.error) == (JobStatus.FAILED, INGEST_INTERRUPTED_ERROR)
