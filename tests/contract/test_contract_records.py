"""Contract tests (memory AND Postgres) for traces, feedback, the eval dataset and episodes."""

import asyncio
import dataclasses
from datetime import UTC, datetime, timedelta

import pytest

from rag_harness_service.core.exceptions import CandidateNotPendingError, FeedbackNotFoundError
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.harness.memory.episodic import InMemoryEpisodicMemory
from rag_harness_service.models.domain import (
    Episode,
    EvalExample,
    FeedbackCandidateState,
    FeedbackRecord,
    TraceRecord,
)
from rag_harness_service.repositories.postgres.records import PostgresEpisodicMemory

T0 = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
PENDING = FeedbackCandidateState.PENDING_REVIEW
APPROVED = FeedbackCandidateState.APPROVED
REJECTED = FeedbackCandidateState.REJECTED


def make_trace(
    trace_id: str = "t1",
    *,
    tenant_id: str = "tenant-a",
    thread_id: str = "th1",
    created_at: datetime = T0,
    **overrides: object,
) -> TraceRecord:
    values: dict[str, object] = {
        "trace_id": trace_id,
        "tenant_id": tenant_id,
        "user_id": "user-1",
        "thread_id": thread_id,
        "question": "how long?",
        "effective_question": "how long are invoices kept?",
        "retrieved_doc_ids": ("doc-a", "doc-b"),
        "retrieved_chunk_ids": ("doc-a:0", "doc-b:1"),
        "answer": "seven years",
        "model_alias": "chat",
        "model_id": "fake/chat",
        "prompt_version": "v1",
        "skill_name": None,
        "skill_version": None,
        "execution_modes": ("retrieval_ok",),
        "citations_verified": True,
        "unknown_citations": (),
        "origin": "api",
        "created_at": created_at,
        "max_classification": None,
    }
    values.update(overrides)
    return TraceRecord(**values)  # type: ignore[arg-type]


def make_feedback(
    feedback_id: str = "f1",
    *,
    tenant_id: str = "tenant-a",
    state: FeedbackCandidateState | None = PENDING,
    created_at: datetime = T0,
    **overrides: object,
) -> FeedbackRecord:
    values: dict[str, object] = {
        "feedback_id": feedback_id,
        "tenant_id": tenant_id,
        "user_id": "user-1",
        "trace_id": "t1",
        "rating": "down",
        "comment": "wrong",
        "corrected_answer": "ten years",
        "candidate_state": state,
        "created_at": created_at,
    }
    values.update(overrides)
    return FeedbackRecord(**values)  # type: ignore[arg-type]


def make_example(
    example_id: str = "e1", *, tenant_id: str = "tenant-a", source: str | None = "f1"
) -> EvalExample:
    return EvalExample(
        example_id=example_id,
        tenant_id=tenant_id,
        question="how long are invoices kept?",
        relevant_doc_ids=("doc-a",),
        reference_answer="ten years",
        source_feedback_id=source,
    )


def make_episode(
    trace_id: str, *, tenant_id: str = "tenant-a", user_id: str = "user-1", offset: int = 0
) -> Episode:
    return Episode(
        tenant_id=tenant_id,
        user_id=user_id,
        thread_id="th1",
        trace_id=trace_id,
        question=f"q-{trace_id}",
        answer=f"a-{trace_id}",
        created_at=T0 + timedelta(seconds=offset),
    )


# ---------------------------------------------------------------- traces


async def test_trace_round_trips_every_field_with_tuples(repos) -> None:
    trace = make_trace(
        model_id=None,
        skill_name="s",
        skill_version="2",
        execution_modes=(),
        retrieved_doc_ids=(),
        retrieved_chunk_ids=(),
        unknown_citations=("x", "y"),
        citations_verified=False,
        origin="eval",
    )
    await repos.traces.save(trace)
    got = await repos.traces.get("tenant-a", "t1")
    assert got == trace
    assert isinstance(got.retrieved_doc_ids, tuple) and isinstance(got.unknown_citations, tuple)


async def test_trace_round_trips_the_retrieval_config_hash_and_diagnostics(repos) -> None:
    diagnostics = {
        "total_ms": 1.5,
        "stages": [{"name": "dense", "ms": 0.5, "kept": 3, "legs": ["dense"], "ok": True}],
        "note": None,
    }
    await repos.traces.save(
        make_trace(retrieval_config_hash="a" * 16, retrieval_diagnostics=diagnostics)
    )
    await repos.traces.save(make_trace("t2"))

    got = await repos.traces.get("tenant-a", "t1")
    plain = await repos.traces.get("tenant-a", "t2")

    assert (got.retrieval_config_hash, got.retrieval_diagnostics) == ("a" * 16, diagnostics)
    assert (plain.retrieval_config_hash, plain.retrieval_diagnostics) == (None, None)
    listed = await repos.traces.list_for_thread("tenant-a", "th1")
    assert [t.retrieval_diagnostics for t in listed] == [diagnostics, None]


@pytest.mark.parametrize("level", [None, *Classification])
async def test_trace_max_classification_round_trips(repos, level) -> None:
    await repos.traces.save(make_trace(max_classification=level))
    got = await repos.traces.get("tenant-a", "t1")
    assert got.max_classification is level


async def test_trace_save_is_idempotent_and_the_first_write_wins(repos) -> None:
    first = make_trace(answer="first")
    await repos.traces.save(first)
    await repos.traces.save(dataclasses.replace(first, answer="second", user_id="other"))
    assert await repos.traces.get("tenant-a", "t1") == first
    assert len(await repos.traces.list_for_thread("tenant-a", "th1")) == 1


async def test_concurrent_saves_of_one_trace_do_not_raise(repos) -> None:
    attempts = [make_trace(answer=f"a{n}") for n in range(6)]
    await asyncio.gather(*(repos.traces.save(t) for t in attempts))
    assert len(await repos.traces.list_for_thread("tenant-a", "th1")) == 1


async def test_trace_reads_are_tenant_scoped(repos) -> None:
    await repos.traces.save(make_trace())
    await repos.traces.save(make_trace(tenant_id="tenant-b", answer="b's"))
    assert (await repos.traces.get("tenant-b", "t1")).answer == "b's"
    assert await repos.traces.get("tenant-c", "t1") is None
    assert await repos.traces.list_for_thread("tenant-c", "th1") == []
    assert [t.answer for t in await repos.traces.list_for_thread("tenant-a", "th1")] == [
        "seven years"
    ]


async def test_same_trace_id_in_two_tenants_does_not_collide(repos) -> None:
    await repos.traces.save(make_trace(answer="a's"))
    await repos.traces.save(make_trace(tenant_id="tenant-b", answer="b's"))
    assert (await repos.traces.get("tenant-a", "t1")).answer == "a's"


async def test_list_for_thread_orders_by_time_then_codepoint_trace_id(repos) -> None:
    # Equal timestamps force the tie-break: codepoint order puts "B" < "_" < "a" and "-" < "0".
    # A locale collation (en_US) would interleave them; COLLATE "C" keeps Python's order.
    ids = ["a", "B", "_x", "-x", "0", "A"]
    for trace_id in ids:
        await repos.traces.save(make_trace(trace_id))
    await repos.traces.save(make_trace("zz-early", created_at=T0 - timedelta(seconds=1)))
    await repos.traces.save(make_trace("other-thread", thread_id="th2"))
    listed = [t.trace_id for t in await repos.traces.list_for_thread("tenant-a", "th1")]
    assert listed == ["zz-early", *sorted(ids)]


# ---------------------------------------------------------------- feedback


async def test_feedback_list_is_in_insertion_order_and_filters_by_state(repos) -> None:
    ids = ["f-z", "f-a", "f-m"]
    for feedback_id in ids:
        await repos.feedback.add(make_feedback(feedback_id))
    await repos.feedback.add(make_feedback("f-plain", state=None, corrected_answer=None))
    assert [r.feedback_id for r in await repos.feedback.list_for_tenant("tenant-a")] == [
        *ids,
        "f-plain",
    ]
    pending = await repos.feedback.list_for_tenant("tenant-a", candidate_state=PENDING)
    assert [r.feedback_id for r in pending] == ids
    assert await repos.feedback.list_for_tenant("tenant-a", candidate_state=APPROVED) == []


async def test_feedback_round_trips_and_get_is_tenant_scoped(repos) -> None:
    record = make_feedback(comment=None)
    await repos.feedback.add(record)
    assert await repos.feedback.get("tenant-a", "f1") == record
    assert await repos.feedback.get("tenant-b", "f1") is None
    assert await repos.feedback.get("tenant-a", "nope") is None
    assert await repos.feedback.list_for_tenant("tenant-b") == []


async def test_duplicate_feedback_id_raises_value_error_per_tenant(repos) -> None:
    await repos.feedback.add(make_feedback())
    with pytest.raises(ValueError):
        await repos.feedback.add(make_feedback(comment="again"))
    await repos.feedback.add(make_feedback(tenant_id="tenant-b"))  # same id, other tenant: fine
    assert (await repos.feedback.get("tenant-a", "f1")).comment == "wrong"


async def test_approve_inserts_exactly_one_example_and_records_the_reviewer(repos) -> None:
    await repos.feedback.add(make_feedback())
    resolved = await repos.feedback.resolve_candidate(
        "tenant-a", "f1", decision=APPROVED, reviewer_id="admin-1", example=make_example()
    )
    assert (resolved.candidate_state, resolved.reviewed_by) == (APPROVED, "admin-1")
    assert resolved.reviewed_at is not None and resolved.reviewed_at >= T0
    assert await repos.feedback.get("tenant-a", "f1") == resolved
    examples = await repos.eval_dataset.list_for_tenant("tenant-a")
    assert [(e.example_id, e.source_feedback_id) for e in examples] == [("e1", "f1")]
    assert await repos.eval_dataset.list_for_tenant("tenant-b") == []


async def test_reject_inserts_no_example(repos) -> None:
    await repos.feedback.add(make_feedback())
    resolved = await repos.feedback.resolve_candidate(
        "tenant-a", "f1", decision=REJECTED, reviewer_id="admin-1", example=None
    )
    assert (resolved.candidate_state, resolved.reviewed_by) == (REJECTED, "admin-1")
    assert await repos.eval_dataset.list_for_tenant("tenant-a") == []


async def test_a_resolved_candidate_cannot_be_resolved_again(repos) -> None:
    await repos.feedback.add(make_feedback())
    await repos.feedback.resolve_candidate(
        "tenant-a", "f1", decision=REJECTED, reviewer_id="admin-1", example=None
    )
    with pytest.raises(CandidateNotPendingError):
        await repos.feedback.resolve_candidate(
            "tenant-a", "f1", decision=APPROVED, reviewer_id="admin-2", example=make_example()
        )
    assert await repos.eval_dataset.list_for_tenant("tenant-a") == []
    assert (await repos.feedback.get("tenant-a", "f1")).reviewed_by == "admin-1"


async def test_a_record_without_a_candidate_state_is_not_pending(repos) -> None:
    await repos.feedback.add(make_feedback(state=None, corrected_answer=None))
    with pytest.raises(CandidateNotPendingError):
        await repos.feedback.resolve_candidate(
            "tenant-a", "f1", decision=REJECTED, reviewer_id="a", example=None
        )


async def test_resolving_an_absent_or_foreign_tenant_candidate_is_not_found(repos) -> None:
    await repos.feedback.add(make_feedback())
    with pytest.raises(FeedbackNotFoundError):
        await repos.feedback.resolve_candidate(
            "tenant-a", "missing", decision=REJECTED, reviewer_id="a", example=None
        )
    with pytest.raises(FeedbackNotFoundError):  # exists, but in another tenant
        await repos.feedback.resolve_candidate(
            "tenant-b",
            "f1",
            decision=APPROVED,
            reviewer_id="a",
            example=make_example(tenant_id="tenant-b"),
        )
    assert (await repos.feedback.get("tenant-a", "f1")).candidate_state is PENDING
    assert await repos.eval_dataset.list_for_tenant("tenant-b") == []


async def test_two_concurrent_approvals_have_exactly_one_winner(repos) -> None:
    await repos.feedback.add(make_feedback())

    async def approve(n: int):
        return await repos.feedback.resolve_candidate(
            "tenant-a",
            "f1",
            decision=APPROVED,
            reviewer_id=f"admin-{n}",
            example=make_example(f"e{n}"),
        )

    results = await asyncio.gather(*(approve(n) for n in range(4)), return_exceptions=True)
    winners = [r for r in results if isinstance(r, FeedbackRecord)]
    losers = [r for r in results if isinstance(r, CandidateNotPendingError)]
    assert len(winners) == 1 and len(losers) == 3
    examples = await repos.eval_dataset.list_for_tenant("tenant-a")
    assert [e.example_id for e in examples] == [f"e{winners[0].reviewed_by[-1]}"]


@pytest.mark.parametrize(
    ("decision", "example_kwargs"),
    [
        (PENDING, {"example": "ok"}),  # not a resolving decision
        (APPROVED, {"example": None}),  # approval without an example
        (REJECTED, {"example": "ok"}),  # rejection with an example
        (APPROVED, {"example": "wrong-tenant"}),
        (APPROVED, {"example": "wrong-source"}),
    ],
)
async def test_resolve_validation_errors_change_nothing(repos, decision, example_kwargs) -> None:
    await repos.feedback.add(make_feedback())
    example = {
        None: None,
        "ok": make_example(),
        "wrong-tenant": make_example(tenant_id="tenant-b"),
        "wrong-source": make_example(source="another"),
    }[example_kwargs["example"]]
    with pytest.raises(ValueError):
        await repos.feedback.resolve_candidate(
            "tenant-a", "f1", decision=decision, reviewer_id="a", example=example
        )
    assert (await repos.feedback.get("tenant-a", "f1")).candidate_state is PENDING
    assert await repos.eval_dataset.list_for_tenant("tenant-a") == []


async def test_a_duplicate_example_id_raises_and_leaves_the_candidate_pending(repos) -> None:
    await repos.eval_dataset.add(make_example("e1", source=None))
    await repos.feedback.add(make_feedback())
    with pytest.raises(ValueError):
        await repos.feedback.resolve_candidate(
            "tenant-a", "f1", decision=APPROVED, reviewer_id="a", example=make_example("e1")
        )
    assert (await repos.feedback.get("tenant-a", "f1")).candidate_state is PENDING
    assert len(await repos.eval_dataset.list_for_tenant("tenant-a")) == 1


# ---------------------------------------------------------------- eval dataset


async def test_eval_dataset_is_ordered_tenant_scoped_and_rejects_duplicates(repos) -> None:
    for example_id in ["e-z", "e-a", "e-m"]:
        await repos.eval_dataset.add(make_example(example_id, source=None))
    await repos.eval_dataset.add(make_example("e-z", tenant_id="tenant-b", source=None))
    listed = await repos.eval_dataset.list_for_tenant("tenant-a")
    assert [e.example_id for e in listed] == ["e-z", "e-a", "e-m"]
    assert listed[0].relevant_doc_ids == ("doc-a",)
    with pytest.raises(ValueError):
        await repos.eval_dataset.add(make_example("e-a", source=None))
    assert len(await repos.eval_dataset.list_for_tenant("tenant-a")) == 3
    assert len(await repos.eval_dataset.list_for_tenant("tenant-b")) == 1
    assert await repos.eval_dataset.list_for_tenant("tenant-c") == []


# ---------------------------------------------------------------- episodes


def episodes_with_bound(repos, max_per_user: int):
    if repos.backend == "memory":
        return InMemoryEpisodicMemory(max_per_user=max_per_user)
    return PostgresEpisodicMemory(repos.db, max_per_user=max_per_user)


async def test_episode_record_is_idempotent_and_recent_is_newest_first(repos) -> None:
    for n in range(4):
        await repos.episodes.record(make_episode(f"t{n}", offset=n))
    await repos.episodes.record(make_episode("t1", offset=99))  # replay: ignored
    recent = await repos.episodes.recent("tenant-a", "user-1", limit=10)
    assert [e.trace_id for e in recent] == ["t3", "t2", "t1", "t0"]
    assert recent[2].question == "q-t1" and recent[2].created_at == T0 + timedelta(seconds=1)
    assert [e.trace_id for e in await repos.episodes.recent("tenant-a", "user-1", limit=2)] == [
        "t3",
        "t2",
    ]
    assert await repos.episodes.recent("tenant-a", "user-1", limit=0) == []


async def test_episodes_are_scoped_by_tenant_and_user(repos) -> None:
    await repos.episodes.record(make_episode("t1"))
    await repos.episodes.record(make_episode("t1", user_id="user-2"))
    await repos.episodes.record(make_episode("t1", tenant_id="tenant-b"))
    assert len(await repos.episodes.recent("tenant-a", "user-1")) == 1
    assert len(await repos.episodes.recent("tenant-a", "user-2")) == 1
    assert len(await repos.episodes.recent("tenant-b", "user-1")) == 1
    assert await repos.episodes.recent("tenant-a", "nobody") == []
    assert await repos.episodes.recent("tenant-c", "user-1") == []


async def test_episodes_are_trimmed_to_max_per_user_per_user(repos) -> None:
    memory = episodes_with_bound(repos, 3)
    for n in range(6):
        await memory.record(make_episode(f"t{n}", offset=n))
    await memory.record(make_episode("other", user_id="user-2"))
    kept = await memory.recent("tenant-a", "user-1", limit=10)
    assert [e.trace_id for e in kept] == ["t5", "t4", "t3"]
    assert len(await memory.recent("tenant-a", "user-2", limit=10)) == 1


async def test_concurrent_episode_writes_respect_the_bound(repos) -> None:
    memory = episodes_with_bound(repos, 3)
    await asyncio.gather(*(memory.record(make_episode(f"t{n}", offset=n)) for n in range(10)))
    assert len(await memory.recent("tenant-a", "user-1", limit=50)) == 3


# ----------------------------------------------------------- thread sources (documents retrieved)


async def seed_thread(repos) -> None:
    traces = repos.traces
    await traces.save(make_trace("a1", retrieved_doc_ids=("d1", "d2"), created_at=T0))
    await traces.save(
        make_trace("a2", retrieved_doc_ids=("d2", "d3"), created_at=T0 + timedelta(minutes=1))
    )
    await traces.save(
        make_trace(
            "b1",
            user_id="user-2",
            retrieved_doc_ids=("other-user",),
            created_at=T0 + timedelta(seconds=30),
        )
    )
    await traces.save(make_trace("t2", thread_id="th2", retrieved_doc_ids=("other-thread",)))
    await traces.save(make_trace("x1", tenant_id="tenant-b", retrieved_doc_ids=("other-tenant",)))


async def test_thread_sources_are_the_users_own_retrieved_documents_of_that_thread(repos):
    await seed_thread(repos)

    sources = await repos.traces.thread_source_doc_ids("tenant-a", "user-1", "th1")

    assert sources == {"d1", "d2", "d3"}  # not user-2's, not another thread's or tenant's


async def test_thread_sources_through_a_trace_stop_at_that_trace(repos):
    await seed_thread(repos)

    through = await repos.traces.thread_source_doc_ids("tenant-a", "user-1", "th1", through="a1")

    assert through == {"d1", "d2"}


async def test_thread_sources_of_an_unknown_thread_user_or_tenant_are_empty(repos):
    await seed_thread(repos)
    traces = repos.traces

    assert await traces.thread_source_doc_ids("tenant-a", "user-1", "nope") == frozenset()
    assert await traces.thread_source_doc_ids("tenant-a", "nobody", "th1") == frozenset()
    assert await traces.thread_source_doc_ids("tenant-c", "user-1", "th1") == frozenset()


async def test_a_trace_keeps_its_source_documents(repos):
    stored = make_trace("s1", source_doc_ids=("doc-z", "doc-a"))
    await repos.traces.save(stored)

    assert await repos.traces.get("tenant-a", "s1") == stored


async def test_thread_sources_include_each_traces_cumulative_sources(repos):
    traces = repos.traces
    await traces.save(make_trace("s1", retrieved_doc_ids=("d1",), source_doc_ids=("lost", "d1")))
    later = T0 + timedelta(seconds=1)
    await traces.save(
        make_trace("s2", retrieved_doc_ids=("d2",), source_doc_ids=("after",), created_at=later)
    )

    everything = await traces.thread_source_doc_ids("tenant-a", "user-1", "th1")
    through = await traces.thread_source_doc_ids("tenant-a", "user-1", "th1", through="s1")

    assert everything == {"d1", "d2", "lost", "after"}
    assert through == {"d1", "lost"}


@pytest.mark.parametrize("through", ["missing", "b1", "t2", "x1"])
async def test_thread_sources_refuse_a_through_trace_that_is_not_this_users_in_this_thread(
    repos, through
):
    await seed_thread(repos)

    with pytest.raises(ValueError, match="unknown trace"):
        await repos.traces.thread_source_doc_ids("tenant-a", "user-1", "th1", through=through)
