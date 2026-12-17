"""Stale authority: stored thread state is served only while every source is readable NOW.

Four ways a caller's authority over a thread's sources can change (a source is deleted, reclassified
up, re-scoped to another department, or the caller continues with a lower-clearance token) against
the four verbs that continue a thread (query, stream, resume, rewind). Every cell must answer the
same `409 THREAD_STALE` body, so the response never says which of them happened.
"""

import dataclasses

import pytest

from rag_harness_service.core.exceptions import AuthorizationError
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.services.provenance import THREAD_STALE_MESSAGE
from tests.api.apihelpers import (
    HIGH_CONFIDENCE_DOC,
    HIGH_CONFIDENCE_QUESTION,
    LOW_CONFIDENCE_DOC,
    LOW_CONFIDENCE_QUESTION,
    ApiRig,
)
from tests.authz import authzgap_helpers as fixtures
from tests.authz.test_authz_gaps_demonstrated import (
    CANDIDATES,
    DOCS,
    LEAKY_DOC,
    LEAKY_QUESTION,
    OWNER_HIGH,
    OWNER_LOW,
    PLAIN_DOC,
    PLAIN_QUESTION,
    THREADS,
    ask,
    checkpoint_with_next,
    ingest,
    make_unreadable,
    reviewer,
)
from tests.fakes import auth_header

make_rig = fixtures.make_rig
rig = fixtures.rig

API = "/api/v1"
VERBS = ["query", "stream", "resume", "rewind"]
CHANGES = ["deleted", "reclassified_up", "rescoped", "clearance_lowered"]
STALE_BODY = {
    "error": {"code": "THREAD_STALE", "message": THREAD_STALE_MESSAGE, "details": {}},
}


async def rescope_to_another_department(rig: ApiRig, doc_id: str) -> None:
    """Documents get a department only through the repository today: move one to a department the
    caller's token does not carry."""
    store = rig.container.vectors._store["tenant-a"]
    entry = store[doc_id]
    store[doc_id] = dataclasses.replace(entry, info=dataclasses.replace(entry.info, department="x"))


async def thread_then_change(
    rig: ApiRig, verb: str, change: str
) -> tuple[str, str, dict[str, str]]:
    """Builds a thread by the author, applies `change`, returns (thread id, checkpoint id or "",
    the headers of the caller who continues it)."""
    lowered = change == "clearance_lowered"
    author = OWNER_HIGH if lowered else OWNER_LOW
    doc, question = (
        (LOW_CONFIDENCE_DOC, LOW_CONFIDENCE_QUESTION)
        if verb == "resume"
        else (HIGH_CONFIDENCE_DOC, HIGH_CONFIDENCE_QUESTION)
    )
    thread = f"stale-{verb}-{change}"
    doc_id = await ingest(rig, doc, "confidential" if lowered else "internal", **author)
    first = await ask(rig, question, thread, **author)
    assert first.status_code == 200, first.text
    checkpoint = ""
    if verb == "rewind":
        listing = await rig.client.get(
            f"{THREADS}/{thread}/checkpoints", headers=auth_header(**author)
        )
        assert listing.status_code == 200, listing.text
        checkpoint = next(
            c["checkpoint_id"]
            for c in listing.json()["checkpoints"]
            if c["next_nodes"] == ["synthesize"]
        )
    if change == "deleted":
        await make_unreadable(rig, doc_id, "deleted")
    elif change == "reclassified_up":
        await make_unreadable(rig, doc_id, "reclassified")
    elif change == "rescoped":
        await rescope_to_another_department(rig, doc_id)
    return thread, checkpoint, auth_header(**OWNER_LOW)


async def continue_thread(rig: ApiRig, verb: str, thread: str, checkpoint: str, headers):
    if verb == "query":
        return await rig.client.post(
            f"{API}/rag/query",
            headers=headers,
            json={"question": PLAIN_QUESTION, "thread_id": thread},
        )
    if verb == "stream":
        return await rig.client.post(
            f"{API}/rag/query/stream",
            headers=headers,
            json={"question": PLAIN_QUESTION, "thread_id": thread},
        )
    if verb == "resume":
        return await rig.client.post(
            f"{THREADS}/{thread}/resume", headers=headers, json={"approved": True}
        )
    return await rig.client.post(
        f"{THREADS}/{thread}/rewind", headers=headers, json={"checkpoint_id": checkpoint}
    )


@pytest.mark.parametrize("change", CHANGES)
@pytest.mark.parametrize("verb", VERBS)
async def test_every_continuation_of_a_stale_thread_answers_the_same_409(
    rig: ApiRig, verb: str, change: str
) -> None:
    thread, checkpoint, headers = await thread_then_change(rig, verb, change)

    response = await continue_thread(rig, verb, thread, checkpoint, headers)

    assert response.status_code == 409, response.text
    assert response.json() == STALE_BODY


async def test_a_fork_from_a_checkpoint_of_a_stale_thread_is_refused_before_it_writes(
    rig: ApiRig,
) -> None:
    thread, checkpoint, headers = await thread_then_change(rig, "rewind", "reclassified_up")
    before = (await rig.client.get(f"{THREADS}/{thread}/checkpoints", headers=headers)).json()

    response = await rig.client.post(
        f"{THREADS}/{thread}/rewind",
        headers=headers,
        json={"checkpoint_id": checkpoint, "question": PLAIN_QUESTION},
    )

    assert response.status_code == 409 and response.json() == STALE_BODY
    after = (await rig.client.get(f"{THREADS}/{thread}/checkpoints", headers=headers)).json()
    assert after == before  # the fork's state write never happened


async def test_a_fresh_thread_and_an_unaffected_thread_keep_working(rig: ApiRig) -> None:
    await ingest(rig, PLAIN_DOC, **OWNER_LOW)
    unaffected = await ask(rig, PLAIN_QUESTION, "unaffected", **OWNER_LOW)
    assert unaffected.status_code == 200
    leaky_id = await ingest(rig, LEAKY_DOC, **OWNER_LOW)
    affected = await ask(rig, LEAKY_QUESTION, "affected", **OWNER_LOW)
    assert affected.status_code == 200
    await make_unreadable(rig, leaky_id, "deleted")

    stale = await ask(rig, PLAIN_QUESTION, "affected", **OWNER_LOW)
    fresh = await ask(rig, PLAIN_QUESTION, "brand-new", **OWNER_LOW)
    again = await ask(rig, PLAIN_QUESTION, "unaffected", **OWNER_LOW)

    assert stale.status_code == 409
    assert fresh.status_code == 200
    assert again.status_code == 200


async def test_the_checkpoint_listing_of_a_stale_thread_is_still_served(rig: ApiRig) -> None:
    thread, _, headers = await thread_then_change(rig, "query", "deleted")

    listing = await rig.client.get(f"{THREADS}/{thread}/checkpoints", headers=headers)

    assert listing.status_code == 200


async def test_another_user_of_the_same_thread_id_is_not_stale_because_of_my_sources(
    rig: ApiRig,
) -> None:
    doc_id = await ingest(rig, HIGH_CONFIDENCE_DOC, **OWNER_LOW)
    mine = await ask(rig, HIGH_CONFIDENCE_QUESTION, "shared-id", **OWNER_LOW)
    assert mine.status_code == 200
    await rig.client.delete(f"{DOCS}/{doc_id}", headers=auth_header(**OWNER_HIGH))

    theirs = await ask(rig, PLAIN_QUESTION, "shared-id", user_id="bob", clearance="internal")

    assert theirs.status_code == 200  # bob's thread is a different thread with no sources


# --- the thread-history half of provenance ---------------------------------------------------


async def _thread_with_an_earlier_unreadable_trace(rig: ApiRig, thread: str) -> str:
    """A real thread whose latest turn cites only a readable document, plus an earlier answered
    turn (a saved trace) that cited a document which then became unreadable. The checkpoint's own
    stored chunks are all readable, so only the answered-turn history can show the staleness."""
    from datetime import UTC, datetime

    from tests.contract.test_contract_records import make_trace

    await ingest(rig, PLAIN_DOC, **OWNER_LOW)
    first = await ask(rig, PLAIN_QUESTION, thread, **OWNER_LOW)
    assert first.status_code == 200, first.text
    hidden_id = await ingest(rig, LEAKY_DOC, **OWNER_LOW)
    await rig.container.traces.save(
        make_trace(
            "earlier-turn",
            thread_id=thread,
            user_id="alice",
            retrieved_doc_ids=(hidden_id,),
            created_at=datetime(2026, 1, 1, tzinfo=UTC),
        )
    )
    await make_unreadable(rig, hidden_id, "reclassified")
    return hidden_id


async def test_an_earlier_turn_citing_an_unreadable_document_makes_a_query_stale(
    rig: ApiRig,
) -> None:
    await _thread_with_an_earlier_unreadable_trace(rig, "hist-query")

    response = await ask(rig, PLAIN_QUESTION, "hist-query", **OWNER_LOW)

    assert response.status_code == 409 and response.json() == STALE_BODY


async def test_an_earlier_turn_citing_an_unreadable_document_makes_a_rewind_stale(
    rig: ApiRig,
) -> None:
    await _thread_with_an_earlier_unreadable_trace(rig, "hist-rewind")
    checkpoint = await checkpoint_with_next(rig, "hist-rewind", "synthesize")

    response = await rig.client.post(
        f"{THREADS}/hist-rewind/rewind",
        headers=auth_header(**OWNER_LOW),
        json={"checkpoint_id": checkpoint},
    )

    assert response.status_code == 409 and response.json() == STALE_BODY


async def test_rewinding_to_an_early_checkpoint_is_refused_when_a_later_turn_is_unreadable(
    rig: ApiRig,
) -> None:
    await ingest(rig, PLAIN_DOC, **OWNER_LOW)
    first = await ask(rig, PLAIN_QUESTION, "over-include", **OWNER_LOW)
    assert first.status_code == 200
    later_id = await ingest(rig, LEAKY_DOC, **OWNER_LOW)
    second = await ask(rig, LEAKY_QUESTION, "over-include", **OWNER_LOW)
    assert later_id in second.json()["retrieved_doc_ids"]
    listing = await rig.client.get(
        f"{THREADS}/over-include/checkpoints", headers=auth_header(**OWNER_LOW)
    )
    early = [c for c in listing.json()["checkpoints"] if c["next_nodes"] == ["synthesize"]][-1]
    assert early["question"] == PLAIN_QUESTION  # the earliest turn's checkpoint, not the latest
    await make_unreadable(rig, later_id, "deleted")

    response = await rig.client.post(
        f"{THREADS}/over-include/rewind",
        headers=auth_header(**OWNER_LOW),
        json={"checkpoint_id": early["checkpoint_id"]},
    )

    assert response.status_code == 409 and response.json() == STALE_BODY


async def test_a_candidate_whose_trace_is_gone_is_hidden_from_the_list_and_not_reviewable(
    rig: ApiRig,
) -> None:
    await ingest(rig, HIGH_CONFIDENCE_DOC, **OWNER_LOW)
    answered = await ask(rig, HIGH_CONFIDENCE_QUESTION, "gone-trace", **OWNER_LOW)
    trace_id = answered.json()["trace_id"]
    submitted = await rig.client.post(
        f"{API}/feedback",
        headers=auth_header(**OWNER_LOW),
        json={"trace_id": trace_id, "rating": "down", "corrected_answer": "better"},
    )
    feedback_id = submitted.json()["feedback_id"]
    before = await rig.client.get(CANDIDATES, headers=reviewer())
    assert [c["feedback_id"] for c in before.json()["candidates"]] == [feedback_id]
    del rig.container.traces._traces[("tenant-a", trace_id)]

    listing = await rig.client.get(CANDIDATES, headers=reviewer())
    decision = await rig.client.post(
        f"{CANDIDATES}/{feedback_id}/review", headers=reviewer(), json={"decision": "approve"}
    )

    assert listing.json()["candidates"] == []
    assert decision.status_code == 409  # unchanged: "the trace behind this feedback is gone"
    assert await rig.container.eval_dataset.list_for_tenant("tenant-a") == []


# --- the review queue ---------------------------------------------------------------------


async def test_the_traces_own_max_classification_is_informational_not_authoritative(
    rig: ApiRig,
) -> None:
    from tests.contract.test_contract_records import make_trace

    doc_id = await ingest(rig, PLAIN_DOC, **OWNER_LOW)
    await rig.container.traces.save(
        make_trace(
            "t-info",
            thread_id="info-thread",
            user_id="alice",
            retrieved_doc_ids=(doc_id,),
            max_classification=Classification.RESTRICTED,  # claims more than the source has
        )
    )
    response = await rig.client.post(
        f"{API}/feedback",
        headers=auth_header(**OWNER_LOW),
        json={"trace_id": "t-info", "rating": "down", "corrected_answer": "better"},
    )
    assert response.status_code == 201, response.text

    listing = await rig.client.get(CANDIDATES, headers=reviewer("internal"))

    assert [c["trace_id"] for c in listing.json()["candidates"]] == ["t-info"]


async def test_rejecting_an_unreadable_candidate_is_a_404_and_leaves_it_pending(
    rig: ApiRig,
) -> None:
    doc_id = await ingest(rig, HIGH_CONFIDENCE_DOC, **OWNER_LOW)
    answered = await ask(rig, HIGH_CONFIDENCE_QUESTION, "review-reject", **OWNER_LOW)
    submitted = await rig.client.post(
        f"{API}/feedback",
        headers=auth_header(**OWNER_LOW),
        json={
            "trace_id": answered.json()["trace_id"],
            "rating": "down",
            "corrected_answer": "better",
        },
    )
    feedback_id = submitted.json()["feedback_id"]
    await make_unreadable(rig, doc_id, "deleted")

    rejected = await rig.client.post(
        f"{CANDIDATES}/{feedback_id}/review", headers=reviewer(), json={"decision": "reject"}
    )

    assert rejected.status_code == 404
    still_pending = await rig.container.feedback.get("tenant-a", feedback_id)
    assert still_pending is not None and still_pending.candidate_state.value == "pending_review"


async def test_the_auditor_role_can_list_the_queue_but_not_decide(rig: ApiRig) -> None:
    auditor = auth_header(user_id="aud", roles=["auditor"])

    listing = await rig.client.get(CANDIDATES, headers=auditor)
    decision = await rig.client.post(
        f"{CANDIDATES}/nope/review", headers=auditor, json={"decision": "approve"}
    )

    assert listing.status_code == 200
    assert decision.status_code == 403


async def test_the_review_service_asks_the_engine_itself(rig: ApiRig) -> None:
    reader = Identity("tenant-a", "r", Classification.INTERNAL, frozenset({"reader"}))

    with pytest.raises(AuthorizationError):
        await rig.container.review.list_pending(reader)
    with pytest.raises(AuthorizationError):
        await rig.container.review.review(reader, "x", approve=True)


# --- diagnostics ----------------------------------------------------------------------------


async def test_public_diagnostics_carry_no_permission_counts(rig: ApiRig) -> None:
    await ingest(rig, HIGH_CONFIDENCE_DOC, **OWNER_LOW)

    response = await ask(rig, HIGH_CONFIDENCE_QUESTION, "diag", **OWNER_LOW)

    diagnostics = response.json()["retrieval"]
    assert set(diagnostics) == {
        "config_hash",
        "total_ms",
        "stages",
        "stale_embedding_chunks",
        "stale_analyzer_chunks",
        "degraded_legs",
    }
    for stage in diagnostics["stages"]:
        assert set(stage) == {"stage", "duration_ms", "n_in", "n_out", "skipped", "error"}


def test_a_chokepoint_failure_stays_in_the_internal_counters_not_the_public_view() -> None:
    from rag_harness_service.retrieval.contracts import RetrievalDiagnostics, StageTrace

    diagnostics = RetrievalDiagnostics(
        config_hash="h",
        total_ms=1.0,
        stages=(StageTrace("verify", 0.1, 3, 1, dropped={"tenant": 2}),),
        permission_violations=2,
    )

    public = diagnostics.to_public()

    assert diagnostics.permission_violations == 2
    assert diagnostics.stages[0].dropped == {"tenant": 2}
    assert "permission_violations" not in public
    assert "dropped" not in public["stages"][0]
