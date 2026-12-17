"""Ingest limits: the per-tenant active-job cap (429, no job created) and the per-process
concurrency cap (extra jobs stay queued while the slots are held)."""

import asyncio

import pytest

from rag_harness_service.core.exceptions import ConflictError, IngestCapacityError
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.models.domain import JobStatus
from tests.data.test_data_ingestion_service import (
    ALICE,
    BOB,
    BlockingEmbeddings,
    GatedEmbeddings,
    build,
    submit,
)


class SlotGatedEmbeddings(GatedEmbeddings):
    """Gates every batch (the empty marker matches all text) until `release` is set."""

    def __init__(self) -> None:
        super().__init__(marker="")


async def _wait_for(predicate, *, limit_s=10.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + limit_s
    while not await predicate():
        assert loop.time() < deadline, "condition never became true"
        await asyncio.sleep(0.005)


async def _status(jobs, job):
    return (await jobs.get(job.tenant_id, job.job_id)).status


async def test_cap_refuses_with_a_429_and_creates_no_job():
    embeddings = BlockingEmbeddings()
    service, jobs, _ = build(embeddings, ingest_max_active_jobs_per_tenant=2)
    await submit(service, ALICE, doc_id="a")
    await submit(service, ALICE, doc_id="b")

    with pytest.raises(IngestCapacityError) as raised:
        await submit(service, ALICE, doc_id="c")

    assert raised.value.http_status == 429
    assert raised.value.code == "INGEST_CAPACITY_EXCEEDED"
    assert await jobs.count_active("tenant-a") == 2
    assert len(service.active_job_keys()) == 2
    embeddings.release.set()
    await service.wait_idle()


async def test_cap_is_per_tenant_so_another_tenant_is_unaffected():
    embeddings = BlockingEmbeddings()
    service, jobs, _ = build(embeddings, ingest_max_active_jobs_per_tenant=1)
    await submit(service, ALICE, doc_id="a")

    await submit(service, BOB, doc_id="a")

    assert await jobs.count_active("tenant-b") == 1
    with pytest.raises(IngestCapacityError):
        await submit(service, ALICE, doc_id="again")
    embeddings.release.set()
    await service.wait_idle()


async def test_cap_frees_up_when_jobs_finish():
    service, _, vectors = build(ingest_max_active_jobs_per_tenant=1)
    await submit(service, ALICE, doc_id="a")
    await service.wait_idle()

    await submit(service, ALICE, doc_id="b")
    await service.wait_idle()

    assert await vectors.get_document_unscoped("tenant-a", "b") is not None


async def test_unreadable_doc_id_is_a_409_not_a_429_even_at_the_cap():
    # The replace pre-check runs before the cap, so the cap is never an existence oracle.
    embeddings = SlotGatedEmbeddings()
    service, _, _ = build(embeddings, ingest_max_active_jobs_per_tenant=1)
    restricted = Identity("tenant-a", "carol", Classification.RESTRICTED)
    embeddings.release.set()
    await submit(service, restricted, classification=Classification.RESTRICTED, doc_id="secret")
    await service.wait_idle()
    embeddings.release.clear()
    await submit(service, restricted, doc_id="filler")  # holds the tenant's only active slot

    with pytest.raises(ConflictError):
        await submit(service, ALICE, doc_id="secret")
    embeddings.release.set()
    await service.wait_idle()


async def test_concurrency_cap_keeps_the_third_job_queued_while_two_hold_the_slots():
    embeddings = SlotGatedEmbeddings()
    service, jobs, _ = build(
        embeddings, ingest_max_concurrent_jobs=2, ingest_max_active_jobs_per_tenant=10
    )
    one = await submit(service, ALICE, doc_id="one")
    two = await submit(service, ALICE, doc_id="two")
    three = await submit(service, ALICE, doc_id="three")

    async def both_running():
        return [await _status(jobs, j) for j in (one, two)] == [JobStatus.RUNNING] * 2

    await _wait_for(both_running)
    await asyncio.sleep(0.05)  # give the third task every chance to (wrongly) start
    assert await _status(jobs, three) is JobStatus.QUEUED

    embeddings.release.set()
    await service.wait_idle()
    assert [await _status(jobs, j) for j in (one, two, three)] == [JobStatus.COMPLETED] * 3


async def test_cancelling_a_job_waiting_for_a_slot_leaves_it_for_recovery():
    embeddings = SlotGatedEmbeddings()
    service, jobs, _ = build(
        embeddings, ingest_max_concurrent_jobs=1, ingest_max_active_jobs_per_tenant=10
    )
    running = await submit(service, ALICE, doc_id="running")
    waiting = await submit(service, ALICE, doc_id="waiting")

    async def first_running():
        return await _status(jobs, running) is JobStatus.RUNNING

    await _wait_for(first_running)
    assert await _status(jobs, waiting) is JobStatus.QUEUED

    embeddings.release.set()
    await service.aclose()

    # Shutdown no longer fails jobs: the waiting job is left queued/running for recovery.
    assert await _status(jobs, waiting) in (JobStatus.QUEUED, JobStatus.RUNNING)
    assert await _status(jobs, running) in (
        JobStatus.QUEUED,
        JobStatus.RUNNING,
        JobStatus.COMPLETED,
    )
