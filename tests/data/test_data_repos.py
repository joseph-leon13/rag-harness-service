"""Job, trace, feedback and eval-dataset repositories are tenant-scoped."""

import dataclasses
from datetime import UTC, datetime, timedelta

import pytest

from rag_harness_service.core.exceptions import JobNotFoundError
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import (
    EvalExample,
    FeedbackCandidateState,
    FeedbackRecord,
    IngestJob,
    JobStatus,
    TraceRecord,
)
from rag_harness_service.repositories.memory import (
    InMemoryEvalDatasetRepository,
    InMemoryFeedbackRepository,
    InMemoryJobRepository,
    InMemoryTraceRepository,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def make_job(tenant="t1", job_id="j1") -> IngestJob:
    return IngestJob(
        job_id=job_id,
        tenant_id=tenant,
        user_id="u",
        doc_id="d",
        source_name="a.txt",
        classification=Classification.PUBLIC,
        status=JobStatus.QUEUED,
        created_at=NOW,
        updated_at=NOW,
    )


def make_trace(tenant="t1", trace_id="tr1", thread="th", answer="a", offset=0) -> TraceRecord:
    return TraceRecord(
        trace_id=trace_id,
        tenant_id=tenant,
        user_id="u",
        thread_id=thread,
        question="q",
        effective_question="q",
        retrieved_doc_ids=(),
        retrieved_chunk_ids=(),
        answer=answer,
        model_alias="smart",
        model_id=None,
        prompt_version="1",
        skill_name=None,
        skill_version=None,
        execution_modes=(),
        citations_verified=True,
        unknown_citations=(),
        origin="api",
        created_at=NOW + timedelta(seconds=offset),
    )


def make_feedback(tenant="t1", fid="f1", state=FeedbackCandidateState.PENDING_REVIEW):
    return FeedbackRecord(
        feedback_id=fid,
        tenant_id=tenant,
        user_id="u",
        trace_id="tr1",
        rating="down",
        comment=None,
        corrected_answer="better",
        candidate_state=state,
        created_at=NOW,
    )


async def test_job_lifecycle_records_error_and_chunk_count():
    repo = InMemoryJobRepository()
    await repo.create(make_job())

    running = await repo.update("t1", "j1", status=JobStatus.RUNNING)
    noted = await repo.update("t1", "j1", status=JobStatus.RUNNING, error="boom")
    done = await repo.update("t1", "j1", status=JobStatus.COMPLETED, chunk_count=3)

    assert running.status is JobStatus.RUNNING
    assert noted.error == "boom"
    assert done.status is JobStatus.COMPLETED and done.chunk_count == 3
    assert done.error is None  # each update overwrites it
    assert done.updated_at >= NOW


async def test_job_chunk_count_survives_update_without_count():
    repo = InMemoryJobRepository()
    await repo.create(make_job())
    await repo.update("t1", "j1", status=JobStatus.COMPLETED, chunk_count=4)

    again = await repo.update("t1", "j1", status=JobStatus.COMPLETED)

    assert again.chunk_count == 4


async def test_job_is_tenant_scoped():
    repo = InMemoryJobRepository()
    await repo.create(make_job("t1", "j1"))

    assert await repo.get("t2", "j1") is None
    with pytest.raises(JobNotFoundError):
        await repo.update("t2", "j1", status=JobStatus.RUNNING)
    assert (await repo.get("t1", "j1")).status is JobStatus.QUEUED


async def test_job_same_id_in_two_tenants_coexists_and_duplicate_rejected():
    repo = InMemoryJobRepository()
    await repo.create(make_job("t1", "j1"))
    await repo.create(make_job("t2", "j1"))

    with pytest.raises(ValueError):
        await repo.create(make_job("t1", "j1"))
    await repo.update("t2", "j1", status=JobStatus.FAILED, error="x")
    assert (await repo.get("t1", "j1")).status is JobStatus.QUEUED


async def test_update_unknown_job_raises():
    with pytest.raises(JobNotFoundError):
        await InMemoryJobRepository().update("t1", "nope", status=JobStatus.RUNNING)


async def test_trace_save_is_idempotent_first_write_wins():
    repo = InMemoryTraceRepository()
    await repo.save(make_trace(answer="first"))
    await repo.save(make_trace(answer="second"))

    assert (await repo.get("t1", "tr1")).answer == "first"
    assert len(await repo.list_for_thread("t1", "th")) == 1


async def test_trace_is_tenant_scoped():
    repo = InMemoryTraceRepository()
    await repo.save(make_trace("t1", "tr1"))
    await repo.save(make_trace("t2", "tr1", answer="other"))

    assert (await repo.get("t2", "tr1")).answer == "other"
    assert await repo.get("t3", "tr1") is None
    assert [r.answer for r in await repo.list_for_thread("t1", "th")] == ["a"]
    assert await repo.list_for_thread("t3", "th") == []


async def test_list_for_thread_filters_and_orders_by_creation():
    repo = InMemoryTraceRepository()
    await repo.save(make_trace(trace_id="late", offset=5))
    await repo.save(make_trace(trace_id="early", offset=1))
    await repo.save(make_trace(trace_id="elsewhere", thread="other"))

    assert [r.trace_id for r in await repo.list_for_thread("t1", "th")] == ["early", "late"]


async def test_feedback_is_tenant_scoped_and_state_filtered():
    repo = InMemoryFeedbackRepository()
    await repo.add(make_feedback("t1", "f1"))
    await repo.add(make_feedback("t1", "f2", FeedbackCandidateState.REJECTED))
    await repo.add(make_feedback("t2", "f3"))

    assert {r.feedback_id for r in await repo.list_for_tenant("t1")} == {"f1", "f2"}
    pending = await repo.list_for_tenant(
        "t1", candidate_state=FeedbackCandidateState.PENDING_REVIEW
    )
    assert [r.feedback_id for r in pending] == ["f1"]
    assert await repo.list_for_tenant("t9") == []


async def test_eval_dataset_is_tenant_scoped():
    repo = InMemoryEvalDatasetRepository()
    example = EvalExample("e1", "t1", "q", ("d",), None, None)
    await repo.add(example)
    await repo.add(dataclasses.replace(example, example_id="e2", tenant_id="t2"))

    assert [e.example_id for e in await repo.list_for_tenant("t1")] == ["e1"]
    assert await repo.list_for_tenant("t3") == []
