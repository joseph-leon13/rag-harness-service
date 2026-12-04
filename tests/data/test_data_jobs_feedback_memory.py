"""In-memory reference semantics for jobs (lease, cap, sweep), feedback (compare-and-set review)
and the eval dataset (duplicate ids)."""

import asyncio
import dataclasses
from datetime import UTC, datetime, timedelta

import pytest

from rag_harness_service.core.exceptions import (
    CandidateNotPendingError,
    FeedbackNotFoundError,
    IngestCapacityError,
    JobNotFoundError,
)
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import (
    EvalExample,
    FeedbackCandidateState,
    FeedbackRecord,
    IngestJob,
    JobStatus,
)
from rag_harness_service.repositories.base import INGEST_INTERRUPTED_ERROR, MIN_STALE_LEASE_SECONDS
from rag_harness_service.repositories.memory import (
    InMemoryEvalDatasetRepository,
    InMemoryFeedbackRepository,
    InMemoryJobRepository,
)

T0 = datetime(2026, 1, 1, tzinfo=UTC)
PENDING = FeedbackCandidateState.PENDING_REVIEW
APPROVED = FeedbackCandidateState.APPROVED
REJECTED = FeedbackCandidateState.REJECTED


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def make_job(tenant="t1", job_id="j1", status=JobStatus.QUEUED) -> IngestJob:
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


# --- jobs: duplicates, cap, count_active ------------------------------------------------------


async def test_duplicate_job_is_a_value_error_and_keeps_the_first():
    repo = InMemoryJobRepository()
    first = make_job()
    await repo.create(first)

    with pytest.raises(ValueError):
        await repo.create(dataclasses.replace(first, source_name="other.txt"))

    assert (await repo.get("t1", "j1")).source_name == "a.txt"


async def test_cap_refuses_with_capacity_error_and_creates_nothing():
    repo = InMemoryJobRepository()
    await repo.create(make_job(job_id="a"), max_active_per_tenant=2)
    await repo.create(make_job(job_id="b"), max_active_per_tenant=2)

    with pytest.raises(IngestCapacityError) as raised:
        await repo.create(make_job(job_id="c"), max_active_per_tenant=2)

    assert raised.value.http_status == 429
    assert await repo.get("t1", "c") is None
    assert await repo.count_active("t1") == 2


async def test_cap_counts_only_queued_and_running_jobs_of_that_tenant():
    repo = InMemoryJobRepository()
    await repo.create(make_job(job_id="done"))
    await repo.update("t1", "done", status=JobStatus.COMPLETED)
    await repo.create(make_job(job_id="bad"))
    await repo.update("t1", "bad", status=JobStatus.FAILED, error="x")
    await repo.create(make_job(tenant="t2", job_id="other"))
    await repo.create(make_job(job_id="running"))
    await repo.update("t1", "running", status=JobStatus.RUNNING)

    await repo.create(make_job(job_id="new"), max_active_per_tenant=2)

    assert await repo.count_active("t1") == 2
    assert await repo.count_active("t2") == 1
    assert await repo.count_active("nobody") == 0


async def test_cap_is_atomic_under_gather():
    repo = InMemoryJobRepository()

    results = await asyncio.gather(
        *(repo.create(make_job(job_id=f"j{i}"), max_active_per_tenant=3) for i in range(10)),
        return_exceptions=True,
    )

    assert sum(result is None for result in results) == 3
    assert sum(isinstance(result, IngestCapacityError) for result in results) == 7
    assert await repo.count_active("t1") == 3


async def test_without_a_cap_create_is_unbounded():
    repo = InMemoryJobRepository()
    for index in range(20):
        await repo.create(make_job(job_id=f"j{index}"))

    assert await repo.count_active("t1") == 20


async def test_update_missing_job_raises_not_found_and_other_tenants_cannot_update():
    repo = InMemoryJobRepository()
    await repo.create(make_job())

    with pytest.raises(JobNotFoundError):
        await repo.update("t2", "j1", status=JobStatus.RUNNING)
    with pytest.raises(JobNotFoundError):
        await repo.update("t1", "missing", status=JobStatus.RUNNING)


async def test_update_overwrites_error_keeps_chunk_count_and_refreshes_updated_at():
    clock = Clock()
    repo = InMemoryJobRepository(clock=clock)
    await repo.create(make_job())
    await repo.update("t1", "j1", status=JobStatus.RUNNING, error="boom", chunk_count=7)
    clock.advance(5)

    updated = await repo.update("t1", "j1", status=JobStatus.COMPLETED)

    assert (updated.error, updated.chunk_count) == (None, 7)
    assert updated.updated_at == T0 + timedelta(seconds=5)


# --- jobs: lease, heartbeat, sweep ------------------------------------------------------------


async def test_fail_stale_fails_every_active_job_across_tenants_and_spares_finished_ones():
    clock = Clock()
    repo = InMemoryJobRepository(clock=clock)
    await repo.create(make_job("t1", "queued"))
    await repo.create(make_job("t2", "running"))
    await repo.update("t2", "running", status=JobStatus.RUNNING)
    await repo.create(make_job("t1", "done"))
    await repo.update("t1", "done", status=JobStatus.COMPLETED)
    clock.advance(MIN_STALE_LEASE_SECONDS)

    failed = await repo.fail_stale(lease_seconds=0)

    assert failed == 2
    for tenant, job_id in (("t1", "queued"), ("t2", "running")):
        job = await repo.get(tenant, job_id)
        assert (job.status, job.error, job.updated_at) == (
            JobStatus.FAILED,
            INGEST_INTERRUPTED_ERROR,
            clock.now,
        )
    assert (await repo.get("t1", "done")).status is JobStatus.COMPLETED


async def test_fail_stale_boundary_is_inclusive_and_fresh_leases_survive():
    clock = Clock()
    repo = InMemoryJobRepository(clock=clock)
    await repo.create(make_job(job_id="old"))
    clock.advance(10)
    await repo.create(make_job(job_id="fresh"))
    clock.advance(40)  # old is 50s stale, fresh is 40s stale

    assert await repo.fail_stale(lease_seconds=60) == 0
    assert await repo.fail_stale(lease_seconds=50) == 1  # exactly at the cutoff

    assert (await repo.get("t1", "old")).status is JobStatus.FAILED
    assert (await repo.get("t1", "fresh")).status is JobStatus.QUEUED


async def test_heartbeat_keeps_a_job_alive_through_the_sweep():
    clock = Clock()
    repo = InMemoryJobRepository(clock=clock)
    await repo.create(make_job(job_id="beating"))
    await repo.create(make_job(job_id="silent"))
    clock.advance(60)

    assert await repo.heartbeat([("t1", "beating")]) == 1
    clock.advance(1)
    assert await repo.fail_stale(lease_seconds=30) == 1

    assert (await repo.get("t1", "beating")).status is JobStatus.QUEUED
    assert (await repo.get("t1", "silent")).status is JobStatus.FAILED


async def test_update_refreshes_the_lease():
    clock = Clock()
    repo = InMemoryJobRepository(clock=clock)
    await repo.create(make_job())
    clock.advance(60)
    await repo.update("t1", "j1", status=JobStatus.RUNNING)
    clock.advance(1)

    assert await repo.fail_stale(lease_seconds=30) == 0


async def test_heartbeat_ignores_finished_missing_and_foreign_keys_and_does_not_revive():
    clock = Clock()
    repo = InMemoryJobRepository(clock=clock)
    await repo.create(make_job(job_id="done"))
    await repo.update("t1", "done", status=JobStatus.COMPLETED)
    await repo.create(make_job(job_id="failed"))
    await repo.update("t1", "failed", status=JobStatus.FAILED, error="x")

    refreshed = await repo.heartbeat(
        [("t1", "done"), ("t1", "failed"), ("t1", "missing"), ("t9", "done")]
    )

    assert refreshed == 0
    assert (await repo.get("t1", "done")).status is JobStatus.COMPLETED
    assert (await repo.get("t1", "failed")).status is JobStatus.FAILED
    assert await repo.heartbeat([]) == 0


async def test_swept_job_stays_failed_after_a_late_heartbeat():
    clock = Clock()
    repo = InMemoryJobRepository(clock=clock)
    await repo.create(make_job())
    clock.advance(100)
    await repo.fail_stale(lease_seconds=50)

    assert await repo.heartbeat([("t1", "j1")]) == 0
    assert (await repo.get("t1", "j1")).status is JobStatus.FAILED


@pytest.mark.parametrize("lease_seconds", [0, -5, -1e9, float("nan")])
async def test_the_sweep_floors_the_lease_so_a_tiny_lease_cannot_fail_a_live_job(lease_seconds):
    clock = Clock()
    repo = InMemoryJobRepository(clock=clock)
    await repo.create(make_job())
    clock.advance(MIN_STALE_LEASE_SECONDS - 1)

    assert await repo.fail_stale(lease_seconds=lease_seconds) == 0
    assert (await repo.get("t1", "j1")).status is JobStatus.QUEUED

    clock.advance(1)  # exactly the floor: stale
    assert await repo.fail_stale(lease_seconds=lease_seconds) == 1


# --- eval dataset -----------------------------------------------------------------------------


def make_example(example_id="e1", tenant="t1", feedback_id: str | None = "f1") -> EvalExample:
    return EvalExample(example_id, tenant, "q", ("d1",), "ref", feedback_id)


async def test_eval_dataset_rejects_duplicates_per_tenant_and_keeps_order():
    repo = InMemoryEvalDatasetRepository()
    await repo.add(make_example("b"))
    await repo.add(make_example("a"))
    await repo.add(make_example("b", tenant="t2"))  # same id in another tenant is fine

    with pytest.raises(ValueError):
        await repo.add(make_example("a"))

    assert [e.example_id for e in await repo.list_for_tenant("t1")] == ["b", "a"]
    assert [e.example_id for e in await repo.list_for_tenant("t2")] == ["b"]


# --- feedback ---------------------------------------------------------------------------------


def make_feedback(feedback_id="f1", tenant="t1", state=PENDING) -> FeedbackRecord:
    return FeedbackRecord(
        feedback_id=feedback_id,
        tenant_id=tenant,
        user_id="u",
        trace_id="tr",
        rating="down",
        comment=None,
        corrected_answer="better",
        candidate_state=state,
        created_at=T0,
    )


async def test_feedback_add_duplicate_is_a_value_error_per_tenant():
    repo = InMemoryFeedbackRepository()
    await repo.add(make_feedback())
    await repo.add(make_feedback(tenant="t2"))

    with pytest.raises(ValueError):
        await repo.add(make_feedback())

    assert [r.feedback_id for r in await repo.list_for_tenant("t1")] == ["f1"]


async def test_feedback_get_is_tenant_scoped_and_list_keeps_insertion_order():
    repo = InMemoryFeedbackRepository()
    for feedback_id in ("z", "a", "m"):
        await repo.add(make_feedback(feedback_id))
    await repo.add(make_feedback("other", tenant="t2"))

    assert (await repo.get("t1", "a")).feedback_id == "a"
    assert await repo.get("t2", "a") is None
    assert await repo.get("t1", "missing") is None
    assert [r.feedback_id for r in await repo.list_for_tenant("t1")] == ["z", "a", "m"]


async def test_approve_inserts_exactly_one_example_and_records_the_reviewer():
    dataset = InMemoryEvalDatasetRepository()
    repo = InMemoryFeedbackRepository(dataset)
    await repo.add(make_feedback())

    resolved = await repo.resolve_candidate(
        "t1", "f1", decision=APPROVED, reviewer_id="admin-1", example=make_example()
    )

    assert resolved.candidate_state is APPROVED
    assert resolved.reviewed_by == "admin-1"
    assert resolved.reviewed_at is not None
    assert await repo.get("t1", "f1") == resolved
    assert [e.example_id for e in await dataset.list_for_tenant("t1")] == ["e1"]
    assert await repo.list_for_tenant("t1", candidate_state=PENDING) == []


async def test_reject_inserts_no_example():
    dataset = InMemoryEvalDatasetRepository()
    repo = InMemoryFeedbackRepository(dataset)
    await repo.add(make_feedback())

    resolved = await repo.resolve_candidate(
        "t1", "f1", decision=REJECTED, reviewer_id="admin-1", example=None
    )

    assert (resolved.candidate_state, resolved.reviewed_by) == (REJECTED, "admin-1")
    assert await dataset.list_for_tenant("t1") == []


async def test_private_dataset_is_used_when_none_is_given():
    repo = InMemoryFeedbackRepository()
    await repo.add(make_feedback())

    await repo.resolve_candidate(
        "t1", "f1", decision=APPROVED, reviewer_id="a", example=make_example()
    )

    assert (await repo.get("t1", "f1")).candidate_state is APPROVED


async def test_missing_and_foreign_tenant_feedback_is_not_found():
    repo = InMemoryFeedbackRepository()
    await repo.add(make_feedback())

    with pytest.raises(FeedbackNotFoundError):
        await repo.resolve_candidate("t1", "nope", decision=REJECTED, reviewer_id="a", example=None)
    with pytest.raises(FeedbackNotFoundError):
        await repo.resolve_candidate("t2", "f1", decision=REJECTED, reviewer_id="a", example=None)

    assert (await repo.get("t1", "f1")).candidate_state is PENDING


@pytest.mark.parametrize("state", [None, APPROVED, REJECTED])
async def test_non_pending_feedback_cannot_be_resolved_again(state):
    dataset = InMemoryEvalDatasetRepository()
    repo = InMemoryFeedbackRepository(dataset)
    await repo.add(make_feedback(state=state))

    with pytest.raises(CandidateNotPendingError):
        await repo.resolve_candidate(
            "t1", "f1", decision=APPROVED, reviewer_id="a", example=make_example()
        )

    assert await dataset.list_for_tenant("t1") == []
    assert (await repo.get("t1", "f1")).reviewed_by is None


async def test_two_concurrent_approvals_have_exactly_one_winner():
    dataset = InMemoryEvalDatasetRepository()
    repo = InMemoryFeedbackRepository(dataset)
    await repo.add(make_feedback())

    results = await asyncio.gather(
        *(
            repo.resolve_candidate(
                "t1",
                "f1",
                decision=APPROVED,
                reviewer_id=f"admin-{i}",
                example=make_example(example_id=f"e{i}"),
            )
            for i in range(2)
        ),
        return_exceptions=True,
    )

    assert sum(isinstance(r, FeedbackRecord) for r in results) == 1
    assert sum(isinstance(r, CandidateNotPendingError) for r in results) == 1
    assert len(await dataset.list_for_tenant("t1")) == 1


async def test_duplicate_example_id_leaves_the_candidate_pending():
    dataset = InMemoryEvalDatasetRepository()
    repo = InMemoryFeedbackRepository(dataset)
    await dataset.add(make_example("taken"))
    await repo.add(make_feedback())

    with pytest.raises(ValueError):
        await repo.resolve_candidate(
            "t1", "f1", decision=APPROVED, reviewer_id="a", example=make_example("taken")
        )

    record = await repo.get("t1", "f1")
    assert (record.candidate_state, record.reviewed_by, record.reviewed_at) == (PENDING, None, None)
    assert len(await dataset.list_for_tenant("t1")) == 1


@pytest.mark.parametrize(
    ("decision", "example"),
    [
        (PENDING, None),
        (PENDING, make_example()),
        (APPROVED, None),
        (REJECTED, make_example()),
        (APPROVED, make_example(tenant="t2")),
        (APPROVED, make_example(feedback_id="other")),
        (APPROVED, make_example(feedback_id=None)),
    ],
    ids=[
        "decision-pending",
        "pending-with-example",
        "approve-without-example",
        "reject-with-example",
        "example-foreign-tenant",
        "example-foreign-feedback",
        "example-without-source",
    ],
)
async def test_invalid_resolution_arguments_raise_value_error_and_change_nothing(decision, example):
    dataset = InMemoryEvalDatasetRepository()
    repo = InMemoryFeedbackRepository(dataset)
    await repo.add(make_feedback())

    with pytest.raises(ValueError):
        await repo.resolve_candidate(
            "t1", "f1", decision=decision, reviewer_id="a", example=example
        )

    assert (await repo.get("t1", "f1")).candidate_state is PENDING
    assert await dataset.list_for_tenant("t1") == []
    assert await dataset.list_for_tenant("t2") == []
