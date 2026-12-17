"""NUL (U+0000) contract: BOTH backends reject it identically at the repository boundary.

Postgres `text` and `jsonb` cannot hold U+0000 (psycopg raises DataError) while the in-memory
reference would happily store it, so the backends used to disagree and a request could 500 on one
only. Every text-bearing repository method now raises the same `UnstorableTextError` (a
ValueError) BEFORE touching storage, on both backends, and a rejected write leaves nothing behind.
"""

from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import pytest

from rag_harness_service.core.flags import FlagName
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.core.text import UnstorableTextError
from rag_harness_service.models.domain import (
    ChunkRecord,
    Episode,
    EvalExample,
    FeedbackCandidateState,
    FeedbackRecord,
    IngestJob,
    JobStatus,
    TraceRecord,
)
from tests.authzhelpers import scope_allowing

T0 = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
BAD = "bad\x00text"
ALL = frozenset(Classification)


def chunk(**overrides: Any) -> ChunkRecord:
    values: dict[str, Any] = {
        "tenant_id": "t1",
        "doc_id": "d1",
        "chunk_id": "d1#00000",
        "text": "clean text",
        "embedding": (1.0, 0.0),
        "classification": Classification.PUBLIC,
        "metadata": {"source_name": "a.txt"},
        "embedding_model": "m1",
    }
    values.update(overrides)
    return ChunkRecord(**values)


def job(**overrides: Any) -> IngestJob:
    values: dict[str, Any] = {
        "job_id": "j1",
        "tenant_id": "t1",
        "user_id": "u",
        "doc_id": "d1",
        "source_name": "a.txt",
        "classification": Classification.PUBLIC,
        "status": JobStatus.QUEUED,
        "created_at": T0,
        "updated_at": T0,
    }
    values.update(overrides)
    return IngestJob(**values)


def trace(**overrides: Any) -> TraceRecord:
    values: dict[str, Any] = {
        "trace_id": "tr1",
        "tenant_id": "t1",
        "user_id": "u",
        "thread_id": "th",
        "question": "q",
        "effective_question": "q2",
        "retrieved_doc_ids": ("d1",),
        "retrieved_chunk_ids": ("d1#00000",),
        "answer": "a",
        "model_alias": "smart",
        "model_id": "fake/smart",
        "prompt_version": "v1",
        "skill_name": None,
        "skill_version": None,
        "execution_modes": ("retrieval",),
        "citations_verified": True,
        "unknown_citations": (),
        "origin": "api",
        "created_at": T0,
        "max_classification": None,
    }
    values.update(overrides)
    return TraceRecord(**values)


def feedback(**overrides: Any) -> FeedbackRecord:
    values: dict[str, Any] = {
        "feedback_id": "f1",
        "tenant_id": "t1",
        "user_id": "u",
        "trace_id": "tr1",
        "rating": "down",
        "comment": "wrong",
        "corrected_answer": "right",
        "candidate_state": FeedbackCandidateState.PENDING_REVIEW,
        "created_at": T0,
    }
    values.update(overrides)
    return FeedbackRecord(**values)


def example(**overrides: Any) -> EvalExample:
    values: dict[str, Any] = {
        "example_id": "e1",
        "tenant_id": "t1",
        "question": "q",
        "relevant_doc_ids": ("d1",),
        "reference_answer": "ref",
        "source_feedback_id": "f1",
    }
    values.update(overrides)
    return EvalExample(**values)


def episode(**overrides: Any) -> Episode:
    values: dict[str, Any] = {
        "tenant_id": "t1",
        "user_id": "u",
        "thread_id": "th",
        "trace_id": "tr1",
        "question": "q",
        "answer": "a",
        "created_at": T0,
    }
    values.update(overrides)
    return Episode(**values)


Call = Callable[[Any], Awaitable[Any]]


def vectors_upsert(chunks: list[ChunkRecord], **kwargs: Any) -> Call:
    async def call(repos: Any) -> Any:
        values = {"owner_user_id": "owner", "source_name": "a.txt", **kwargs}
        doc_id = values.pop("doc_id", "d1")
        return await repos.vectors.upsert_document("t1", doc_id, chunks, **values)

    return call


# (case id, call). EVERY text-bearing argument of EVERY repository method has a row here; the
# source-scan gate in tests/core/test_core_text_gate.py proves no method escapes the guard.
CASES: list[tuple[str, Call]] = [
    # --- vectors
    ("vectors.upsert.chunk_text", vectors_upsert([chunk(text=BAD)])),
    ("vectors.upsert.chunk_id", vectors_upsert([chunk(chunk_id="d1#\x00")])),
    ("vectors.upsert.chunk_doc_id", vectors_upsert([chunk(doc_id=BAD)])),
    ("vectors.upsert.chunk_tenant", vectors_upsert([chunk(tenant_id=BAD)])),
    ("vectors.upsert.chunk_embedding_model", vectors_upsert([chunk(embedding_model=BAD)])),
    ("vectors.upsert.metadata_value", vectors_upsert([chunk(metadata={"k": BAD})])),
    ("vectors.upsert.metadata_key", vectors_upsert([chunk(metadata={BAD: "v"})])),
    ("vectors.upsert.second_chunk", vectors_upsert([chunk(), chunk(chunk_id="d1#2", text=BAD)])),
    ("vectors.upsert.source_name", vectors_upsert([chunk()], source_name=BAD)),
    ("vectors.upsert.owner", vectors_upsert([chunk()], owner_user_id=BAD)),
    ("vectors.upsert.doc_id", vectors_upsert([chunk(doc_id=BAD)], doc_id=BAD)),
    ("vectors.get_document.doc_id", lambda r: r.vectors.get_document_unscoped("t1", BAD)),
    ("vectors.get_document.tenant", lambda r: r.vectors.get_document_unscoped(BAD, "d1")),
    (
        "vectors.get_document_classification",
        lambda r: r.vectors.get_document_classification("t1", BAD),
    ),
    ("vectors.delete_document.doc_id", lambda r: r.vectors.delete_document("t1", BAD)),
    ("vectors.delete_document.tenant", lambda r: r.vectors.delete_document(BAD, "d1")),
    (
        "vectors.reclassify.doc_id",
        lambda r: r.vectors.reclassify_document("t1", BAD, Classification.PUBLIC),
    ),
    (
        "vectors.reclassify.tenant",
        lambda r: r.vectors.reclassify_document(BAD, "d1", Classification.PUBLIC),
    ),
    (
        "vectors.search.model",
        lambda r: r.vectors.search(
            "t1", (1.0, 0.0), embedding_model=BAD, scope=scope_allowing("t1", ALL), top_k=3
        ),
    ),
    (
        "vectors.search.tenant",
        lambda r: r.vectors.search(
            BAD, (1.0, 0.0), embedding_model="m1", scope=scope_allowing("t1", ALL), top_k=3
        ),
    ),
    (
        "vectors.count_stale.model",
        lambda r: r.vectors.count_stale_embeddings(
            "t1", embedding_model=BAD, embedding_dim=2, scope=scope_allowing("t1", ALL)
        ),
    ),
    ("vectors.count.tenant", lambda r: r.vectors.count(BAD)),
    # --- jobs
    ("jobs.create.job_id", lambda r: r.jobs.create(job(job_id=BAD))),
    ("jobs.create.tenant", lambda r: r.jobs.create(job(tenant_id=BAD))),
    ("jobs.create.user", lambda r: r.jobs.create(job(user_id=BAD))),
    ("jobs.create.doc_id", lambda r: r.jobs.create(job(doc_id=BAD))),
    ("jobs.create.source_name", lambda r: r.jobs.create(job(source_name=BAD))),
    ("jobs.create.error", lambda r: r.jobs.create(job(error=BAD))),
    ("jobs.get.job_id", lambda r: r.jobs.get("t1", BAD)),
    ("jobs.get.tenant", lambda r: r.jobs.get(BAD, "j1")),
    (
        "jobs.update.error",
        lambda r: r.jobs.update("t1", "j1", status=JobStatus.FAILED, error=BAD),
    ),
    ("jobs.update.job_id", lambda r: r.jobs.update("t1", BAD, status=JobStatus.RUNNING)),
    ("jobs.count_active.tenant", lambda r: r.jobs.count_active(BAD)),
    ("jobs.heartbeat.keys", lambda r: r.jobs.heartbeat([("t1", "ok"), ("t1", BAD)])),
    # --- traces
    ("traces.save.trace_id", lambda r: r.traces.save(trace(trace_id=BAD))),
    ("traces.save.question", lambda r: r.traces.save(trace(question=BAD))),
    ("traces.save.effective_question", lambda r: r.traces.save(trace(effective_question=BAD))),
    ("traces.save.answer", lambda r: r.traces.save(trace(answer=BAD))),
    ("traces.save.thread_id", lambda r: r.traces.save(trace(thread_id=BAD))),
    ("traces.save.doc_ids", lambda r: r.traces.save(trace(retrieved_doc_ids=("d1", BAD)))),
    ("traces.save.chunk_ids", lambda r: r.traces.save(trace(retrieved_chunk_ids=(BAD,)))),
    ("traces.save.unknown_citations", lambda r: r.traces.save(trace(unknown_citations=(BAD,)))),
    ("traces.save.modes", lambda r: r.traces.save(trace(execution_modes=(BAD,)))),
    ("traces.save.model_alias", lambda r: r.traces.save(trace(model_alias=BAD))),
    ("traces.save.model_id", lambda r: r.traces.save(trace(model_id=BAD))),
    ("traces.save.prompt_version", lambda r: r.traces.save(trace(prompt_version=BAD))),
    ("traces.save.skill_name", lambda r: r.traces.save(trace(skill_name=BAD))),
    ("traces.save.skill_version", lambda r: r.traces.save(trace(skill_version=BAD))),
    ("traces.get.trace_id", lambda r: r.traces.get("t1", BAD)),
    ("traces.list_for_thread.thread", lambda r: r.traces.list_for_thread("t1", BAD)),
    # --- feedback
    ("feedback.add.comment", lambda r: r.feedback.add(feedback(comment=BAD))),
    ("feedback.add.corrected_answer", lambda r: r.feedback.add(feedback(corrected_answer=BAD))),
    ("feedback.add.feedback_id", lambda r: r.feedback.add(feedback(feedback_id=BAD))),
    ("feedback.add.trace_id", lambda r: r.feedback.add(feedback(trace_id=BAD))),
    ("feedback.add.user_id", lambda r: r.feedback.add(feedback(user_id=BAD))),
    ("feedback.add.reviewed_by", lambda r: r.feedback.add(feedback(reviewed_by=BAD))),
    ("feedback.get.feedback_id", lambda r: r.feedback.get("t1", BAD)),
    ("feedback.list.tenant", lambda r: r.feedback.list_for_tenant(BAD)),
    (
        "feedback.resolve.reviewer",
        lambda r: r.feedback.resolve_candidate(
            "t1",
            "f1",
            decision=FeedbackCandidateState.REJECTED,
            reviewer_id=BAD,
            example=None,
        ),
    ),
    (
        "feedback.resolve.example_question",
        lambda r: r.feedback.resolve_candidate(
            "t1",
            "f1",
            decision=FeedbackCandidateState.APPROVED,
            reviewer_id="rev",
            example=example(question=BAD),
        ),
    ),
    (
        "feedback.resolve.example_reference_answer",
        lambda r: r.feedback.resolve_candidate(
            "t1",
            "f1",
            decision=FeedbackCandidateState.APPROVED,
            reviewer_id="rev",
            example=example(reference_answer=BAD),
        ),
    ),
    (
        "feedback.resolve.example_doc_ids",
        lambda r: r.feedback.resolve_candidate(
            "t1",
            "f1",
            decision=FeedbackCandidateState.APPROVED,
            reviewer_id="rev",
            example=example(relevant_doc_ids=(BAD,)),
        ),
    ),
    # --- eval dataset
    ("eval.add.question", lambda r: r.eval_dataset.add(example(question=BAD))),
    ("eval.add.reference_answer", lambda r: r.eval_dataset.add(example(reference_answer=BAD))),
    ("eval.add.doc_ids", lambda r: r.eval_dataset.add(example(relevant_doc_ids=("ok", BAD)))),
    ("eval.add.example_id", lambda r: r.eval_dataset.add(example(example_id=BAD))),
    ("eval.add.source_feedback_id", lambda r: r.eval_dataset.add(example(source_feedback_id=BAD))),
    ("eval.list.tenant", lambda r: r.eval_dataset.list_for_tenant(BAD)),
    # --- episodes
    ("episodes.record.question", lambda r: r.episodes.record(episode(question=BAD))),
    ("episodes.record.answer", lambda r: r.episodes.record(episode(answer=BAD))),
    ("episodes.record.trace_id", lambda r: r.episodes.record(episode(trace_id=BAD))),
    ("episodes.record.user_id", lambda r: r.episodes.record(episode(user_id=BAD))),
    ("episodes.record.thread_id", lambda r: r.episodes.record(episode(thread_id=BAD))),
    ("episodes.recent.user", lambda r: r.episodes.recent("t1", BAD)),
    ("episodes.recent.tenant", lambda r: r.episodes.recent(BAD, "u")),
    # --- flags
    ("flags.set.updated_by", lambda r: r.flags.set(FlagName.LLM_JUDGE, True, updated_by=BAD)),
]


@pytest.mark.parametrize(("case", "call"), CASES, ids=[case for case, _ in CASES])
async def test_every_text_bearing_repository_argument_rejects_nul_identically(
    repos, case: str, call: Call
) -> None:
    with pytest.raises(UnstorableTextError, match="NUL") as raised:
        await call(repos)

    assert isinstance(raised.value, ValueError)
    assert BAD not in str(raised.value)  # the value is never echoed back


async def test_a_rejected_upsert_leaves_no_document_and_no_chunks(repos) -> None:
    chunks = [chunk(), chunk(chunk_id="d1#00001", text=BAD)]

    with pytest.raises(UnstorableTextError):
        await repos.vectors.upsert_document(
            "t1", "d1", chunks, owner_user_id="owner", source_name="a.txt"
        )

    assert await repos.vectors.get_document_unscoped("t1", "d1") is None
    assert await repos.vectors.count("t1") == 0


async def test_a_rejected_replacement_keeps_the_previous_version(repos) -> None:
    await repos.vectors.upsert_document(
        "t1", "d1", [chunk()], owner_user_id="owner", source_name="a.txt"
    )

    with pytest.raises(UnstorableTextError):
        await repos.vectors.upsert_document(
            "t1", "d1", [chunk(text=BAD)], owner_user_id="owner", source_name="b.txt"
        )

    info = await repos.vectors.get_document_unscoped("t1", "d1")
    assert info is not None and info.source_name == "a.txt" and info.chunk_count == 1


async def test_rejected_writes_leave_every_other_store_empty(repos) -> None:
    for call in (
        lambda: repos.jobs.create(job(source_name=BAD)),
        lambda: repos.traces.save(trace(answer=BAD)),
        lambda: repos.feedback.add(feedback(comment=BAD)),
        lambda: repos.eval_dataset.add(example(question=BAD)),
        lambda: repos.episodes.record(episode(answer=BAD)),
    ):
        with pytest.raises(UnstorableTextError):
            await call()

    assert await repos.jobs.get("t1", "j1") is None
    assert await repos.traces.get("t1", "tr1") is None
    assert await repos.feedback.get("t1", "f1") is None
    assert await repos.eval_dataset.list_for_tenant("t1") == []
    assert await repos.episodes.recent("t1", "u") == []


async def test_a_rejected_review_leaves_the_candidate_pending(repos) -> None:
    await repos.feedback.add(feedback())

    with pytest.raises(UnstorableTextError):
        await repos.feedback.resolve_candidate(
            "t1",
            "f1",
            decision=FeedbackCandidateState.APPROVED,
            reviewer_id="rev",
            example=example(question=BAD),
        )

    stored = await repos.feedback.get("t1", "f1")
    assert stored.candidate_state is FeedbackCandidateState.PENDING_REVIEW
    assert await repos.eval_dataset.list_for_tenant("t1") == []


async def test_other_control_characters_and_a_literal_backslash_u0000_still_round_trip(
    repos,
) -> None:
    """The guard rejects exactly U+0000: other control characters, line separators, emoji and the
    six characters backslash-u-0-0-0-0 are storable on both backends and come back unchanged."""
    awkward = "tab\there\nnew \x01\x1f   \U0001f600 \\u0000 quote'\" percent%s"

    await repos.vectors.upsert_document(
        "t1",
        "d1",
        [chunk(text=awkward, metadata={awkward: awkward})],
        owner_user_id="owner",
        source_name=awkward,
    )
    await repos.traces.save(trace(question=awkward, answer=awkward))
    await repos.feedback.add(feedback(comment=awkward, corrected_answer=awkward))
    await repos.episodes.record(episode(question=awkward, answer=awkward))
    await repos.jobs.create(job(source_name=awkward))
    await repos.jobs.update("t1", "j1", status=JobStatus.FAILED, error=awkward)

    hits = await repos.vectors.search(
        "t1", (1.0, 0.0), embedding_model="m1", scope=scope_allowing("t1", ALL), top_k=1
    )
    assert hits[0].chunk.text == awkward and dict(hits[0].chunk.metadata) == {awkward: awkward}
    assert (await repos.vectors.get_document_unscoped("t1", "d1")).source_name == awkward
    stored_trace = await repos.traces.get("t1", "tr1")
    assert (stored_trace.question, stored_trace.answer) == (awkward, awkward)
    stored_feedback = await repos.feedback.get("t1", "f1")
    assert (stored_feedback.comment, stored_feedback.corrected_answer) == (awkward, awkward)
    assert (await repos.episodes.recent("t1", "u"))[0].answer == awkward
    stored_job = await repos.jobs.get("t1", "j1")
    assert (stored_job.source_name, stored_job.error) == (awkward, awkward)


async def test_a_dataclass_replaced_to_carry_nul_is_still_rejected(repos) -> None:
    # frozen/slots dataclasses are scanned field by field, however they were built
    with pytest.raises(UnstorableTextError):
        await repos.traces.save(replace(trace(), answer="a\x00"))
