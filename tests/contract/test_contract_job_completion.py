"""An upsert with a job_id completes that job atomically, and only an active one; a finished job
never changes status. Identical on the in-memory reference and Postgres."""

import asyncio

import pytest

from rag_harness_service.core.exceptions import JobNotActiveError
from rag_harness_service.models.domain import JobStatus
from rag_harness_service.repositories.memory import InMemoryVectorRepository
from tests.contract.test_contract_jobs import make_job
from tests.contract.test_contract_vector import chunk, upsert

ACTIVE = [JobStatus.QUEUED, JobStatus.RUNNING]
FINISHED = [JobStatus.COMPLETED, JobStatus.FAILED]


async def write(repos, *, job_id="j1", size=1, **kwargs):
    chunks = [chunk("t1", "d", index, (1.0, 0.0)) for index in range(size)]
    return await upsert(repos.vectors, "t1", "d", chunks, job_id=job_id, **kwargs)


async def chunk_count(repos) -> int:
    info = await repos.vectors.get_document_unscoped("t1", "d")
    return 0 if info is None else info.chunk_count


@pytest.mark.parametrize("status", ACTIVE)
async def test_the_write_completes_an_active_job(repos, status):
    await repos.jobs.create(make_job(status=status))

    assert await write(repos, size=2) == 2

    done = await repos.jobs.get("t1", "j1")
    assert (done.status, done.chunk_count, done.error) == (JobStatus.COMPLETED, 2, None)
    assert done.updated_at > done.created_at
    assert await chunk_count(repos) == 2


@pytest.mark.parametrize("status", FINISHED)
async def test_a_finished_job_refuses_the_write_and_nothing_changes(repos, status):
    await repos.jobs.create(make_job())
    await upsert(repos.vectors, "t1", "d", [chunk("t1", "d", 0, (1.0, 0.0))])
    await repos.jobs.update("t1", "j1", status=status, error="why")
    before = await repos.jobs.get("t1", "j1")

    with pytest.raises(JobNotActiveError):
        await write(repos, size=3)

    assert await repos.jobs.get("t1", "j1") == before
    assert await chunk_count(repos) == 1


@pytest.mark.parametrize("job_id", ["missing", "theirs"])
async def test_an_unknown_or_another_tenants_job_refuses_the_write(repos, job_id):
    await repos.jobs.create(make_job("t2", "theirs"))

    with pytest.raises(JobNotActiveError):
        await write(repos, job_id=job_id)

    assert await chunk_count(repos) == 0
    assert (await repos.jobs.get("t2", "theirs")).status is JobStatus.QUEUED


async def test_a_refusing_guard_leaves_the_job_active(repos):
    await repos.jobs.create(make_job())

    def refuse(_):
        raise PermissionError("no")

    with pytest.raises(PermissionError):
        await write(repos, guard=refuse)

    assert (await repos.jobs.get("t1", "j1")).status is JobStatus.QUEUED
    assert await chunk_count(repos) == 0


async def test_a_write_without_a_job_leaves_jobs_alone(repos):
    await repos.jobs.create(make_job())

    await write(repos, job_id=None)

    assert (await repos.jobs.get("t1", "j1")).status is JobStatus.QUEUED
    assert await chunk_count(repos) == 1


async def test_of_two_writes_for_one_job_exactly_one_happens(repos):
    await repos.jobs.create(make_job())

    results = await asyncio.gather(
        write(repos, size=1), write(repos, size=2), return_exceptions=True
    )

    won = [r for r in results if isinstance(r, int)]
    assert [type(r) for r in results if not isinstance(r, int)] == [JobNotActiveError]
    assert await chunk_count(repos) == won[0]
    assert (await repos.jobs.get("t1", "j1")).chunk_count == won[0]


@pytest.mark.parametrize(
    ("finished", "target"),
    [(f, t) for f in FINISHED for t in [*ACTIVE, *FINISHED] if t is not f],
)
async def test_update_never_moves_a_finished_job_to_another_status(repos, finished, target):
    await repos.jobs.create(make_job())
    before = await repos.jobs.update("t1", "j1", status=finished, error="why")

    with pytest.raises(JobNotActiveError):
        await repos.jobs.update("t1", "j1", status=target)

    assert await repos.jobs.get("t1", "j1") == before


async def test_a_memory_repository_without_a_job_store_refuses_a_job_write():
    with pytest.raises(ValueError, match="job store"):
        await upsert(
            InMemoryVectorRepository(), "t1", "d", [chunk("t1", "d", 0, (1.0,))], job_id="j1"
        )
