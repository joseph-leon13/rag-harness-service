"""The human review step over HTTP: admin-only, tenant-scoped, classification-scoped, once-only."""

from datetime import UTC, datetime

from rag_harness_service.core.security.identity import Classification
from tests.api.apihelpers import ApiRig
from tests.contract.test_contract_records import make_trace
from tests.fakes import auth_header

FEEDBACK = "/api/v1/feedback"
CANDIDATES = f"{FEEDBACK}/candidates"
ADMIN = {"roles": ["admin"]}
NOW = datetime(2026, 3, 1, tzinfo=UTC)


async def seed_candidate(
    rig: ApiRig,
    *,
    tenant_id: str = "tenant-a",
    trace_id: str = "t1",
    max_classification: Classification | None = None,
    corrected_answer: str = "Invoices are kept for ten years.",
    user_id: str = "user-1",
    doc_ids: tuple[str, ...] = ("doc-a", "doc-b"),
) -> str:
    """A trace saved directly (so its sources are controlled) plus a real submission. The trace's
    source documents are real indexed documents at the trace's classification: the review gate
    judges the CURRENT sources, and a source that does not exist hides the candidate."""
    level = (max_classification or Classification.INTERNAL).value
    for doc_id in doc_ids:
        uploaded = await rig.ingest(
            f"source text of {doc_id}".encode(),
            headers=auth_header(tenant_id=tenant_id, user_id=user_id, clearance="restricted"),
            doc_id=doc_id,
            classification=level,
        )
        assert uploaded.status_code == 202, uploaded.text
    await rig.container.traces.save(
        make_trace(
            trace_id,
            tenant_id=tenant_id,
            max_classification=max_classification,
            created_at=NOW,
            user_id=user_id,
            retrieved_doc_ids=doc_ids,
        )
    )
    response = await rig.client.post(
        FEEDBACK,
        headers=auth_header(tenant_id=tenant_id, user_id=user_id),
        json={
            "trace_id": trace_id,
            "rating": "down",
            "comment": "wrong",
            "corrected_answer": corrected_answer,
        },
    )
    assert response.status_code == 201, response.text
    return response.json()["feedback_id"]


def review(rig: ApiRig, feedback_id: str, body: dict, **who: object):
    return rig.client.post(
        f"{CANDIDATES}/{feedback_id}/review",
        headers=auth_header(**{**ADMIN, **who}),
        json=body,
    )


async def test_non_admin_is_403_on_both_review_routes(rig: ApiRig) -> None:
    feedback_id = await seed_candidate(rig)
    listing = await rig.client.get(CANDIDATES, headers=auth_header())
    decision = await review(rig, feedback_id, {"decision": "approve"}, roles=["viewer"])
    assert (listing.status_code, decision.status_code) == (403, 403)
    assert await rig.container.eval_dataset.list_for_tenant("tenant-a") == []
    assert (await rig.container.feedback.get("tenant-a", feedback_id)).candidate_state.value == (
        "pending_review"
    )


async def test_unauthenticated_review_is_401(rig: ApiRig) -> None:
    assert (await rig.client.get(CANDIDATES)).status_code == 401
    assert (
        await rig.client.post(f"{CANDIDATES}/x/review", json={"decision": "reject"})
    ).status_code == 401


async def test_list_shows_pending_candidates_with_question_and_answer(rig: ApiRig) -> None:
    feedback_id = await seed_candidate(rig)
    response = await rig.client.get(CANDIDATES, headers=auth_header(**ADMIN))
    assert response.status_code == 200
    (item,) = response.json()["candidates"]
    assert item["feedback_id"] == feedback_id and item["trace_id"] == "t1"
    assert item["rating"] == "down" and item["comment"] == "wrong"
    assert item["corrected_answer"] == "Invoices are kept for ten years."
    assert item["question"] == "how long are invoices kept?" and item["answer"] == "seven years"
    assert item["created_at"]


async def test_list_is_tenant_scoped_limited_and_validates_the_limit(rig: ApiRig) -> None:
    await seed_candidate(rig, trace_id="t1")
    await seed_candidate(rig, trace_id="t2")
    await seed_candidate(rig, trace_id="t3")
    await seed_candidate(rig, tenant_id="tenant-b", trace_id="tb")
    limited = await rig.client.get(f"{CANDIDATES}?limit=2", headers=auth_header(**ADMIN))
    assert [c["trace_id"] for c in limited.json()["candidates"]] == ["t1", "t2"]
    other = await rig.client.get(CANDIDATES, headers=auth_header(tenant_id="tenant-b", **ADMIN))
    assert [c["trace_id"] for c in other.json()["candidates"]] == ["tb"]
    for bad in ("0", "201", "x"):
        response = await rig.client.get(f"{CANDIDATES}?limit={bad}", headers=auth_header(**ADMIN))
        assert response.status_code == 422


async def test_list_hides_candidates_whose_trace_the_reviewer_cannot_read(rig: ApiRig) -> None:
    await seed_candidate(rig, trace_id="open", doc_ids=("open-doc",))
    await seed_candidate(
        rig,
        trace_id="secret",
        max_classification=Classification.RESTRICTED,
        doc_ids=("secret-doc",),
    )
    low = await rig.client.get(CANDIDATES, headers=auth_header(clearance="internal", **ADMIN))
    assert [c["trace_id"] for c in low.json()["candidates"]] == ["open"]
    high = await rig.client.get(CANDIDATES, headers=auth_header(clearance="restricted", **ADMIN))
    assert [c["trace_id"] for c in high.json()["candidates"]] == ["open", "secret"]


async def test_approve_adds_one_linked_example_and_marks_the_candidate(rig: ApiRig) -> None:
    feedback_id = await seed_candidate(rig)
    before = len(await rig.container.eval_dataset.list_for_tenant("tenant-a"))
    response = await review(rig, feedback_id, {"decision": "approve"}, user_id="admin-7")
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["feedback_id"], body["candidate_state"]) == (feedback_id, "approved")
    examples = await rig.container.eval_dataset.list_for_tenant("tenant-a")
    assert len(examples) == before + 1
    (example,) = examples
    assert example.example_id == body["eval_example_id"]
    assert example.source_feedback_id == feedback_id
    assert example.question == "how long are invoices kept?"
    assert example.reference_answer == "Invoices are kept for ten years."
    assert example.relevant_doc_ids == ("doc-a", "doc-b")  # defaults to the trace's retrieval
    record = await rig.container.feedback.get("tenant-a", feedback_id)
    assert (record.candidate_state.value, record.reviewed_by) == ("approved", "admin-7")
    assert record.reviewed_at is not None


async def test_approve_may_override_the_relevant_documents(rig: ApiRig) -> None:
    feedback_id = await seed_candidate(rig)
    response = await review(
        rig, feedback_id, {"decision": "approve", "relevant_doc_ids": ["policy.pdf", "doc-x"]}
    )
    assert response.status_code == 200
    (example,) = await rig.container.eval_dataset.list_for_tenant("tenant-a")
    assert example.relevant_doc_ids == ("policy.pdf", "doc-x")


async def test_invalid_review_bodies_are_422_and_change_nothing(rig: ApiRig) -> None:
    feedback_id = await seed_candidate(rig)
    bad_bodies = [
        {"decision": "maybe"},
        {},
        {"decision": "approve", "relevant_doc_ids": ["has space"]},
        {"decision": "approve", "relevant_doc_ids": ["../etc"]},
        {"decision": "approve", "relevant_doc_ids": [f"d{n}" for n in range(51)]},
        {"decision": "approve", "extra": 1},
    ]
    for body in bad_bodies:
        assert (await review(rig, feedback_id, body)).status_code == 422, body
    assert await rig.container.eval_dataset.list_for_tenant("tenant-a") == []
    record = await rig.container.feedback.get("tenant-a", feedback_id)
    assert record.candidate_state.value == "pending_review"


async def test_reject_adds_nothing_to_the_eval_dataset(rig: ApiRig) -> None:
    feedback_id = await seed_candidate(rig)
    response = await review(rig, feedback_id, {"decision": "reject"})
    assert response.status_code == 200
    assert response.json() == {
        "feedback_id": feedback_id,
        "candidate_state": "rejected",
        "eval_example_id": None,
    }
    assert await rig.container.eval_dataset.list_for_tenant("tenant-a") == []
    again = await rig.client.get(CANDIDATES, headers=auth_header(**ADMIN))
    assert again.json()["candidates"] == []


async def test_a_second_review_is_409_and_adds_no_second_example(rig: ApiRig) -> None:
    feedback_id = await seed_candidate(rig)
    assert (await review(rig, feedback_id, {"decision": "approve"})).status_code == 200
    second = await review(rig, feedback_id, {"decision": "approve"})
    assert second.status_code == 409
    assert second.json()["error"]["code"] == "CANDIDATE_NOT_PENDING"
    assert (await review(rig, feedback_id, {"decision": "reject"})).status_code == 409
    assert len(await rig.container.eval_dataset.list_for_tenant("tenant-a")) == 1


async def test_cross_tenant_review_is_404_and_changes_nothing(rig: ApiRig) -> None:
    feedback_id = await seed_candidate(rig, tenant_id="tenant-a")
    response = await review(rig, feedback_id, {"decision": "approve"}, tenant_id="tenant-b")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "FEEDBACK_NOT_FOUND"
    assert await rig.container.eval_dataset.list_for_tenant("tenant-b") == []
    assert await rig.container.eval_dataset.list_for_tenant("tenant-a") == []
    record = await rig.container.feedback.get("tenant-a", feedback_id)
    assert record.candidate_state.value == "pending_review"


async def test_unknown_feedback_id_is_404(rig: ApiRig) -> None:
    assert (await review(rig, "nope", {"decision": "reject"})).status_code == 404


async def test_unreadable_classification_is_404_like_an_absent_candidate(rig: ApiRig) -> None:
    feedback_id = await seed_candidate(rig, max_classification=Classification.CONFIDENTIAL)
    blocked = await review(rig, feedback_id, {"decision": "approve"}, clearance="internal")
    absent = await review(rig, "does-not-exist", {"decision": "approve"}, clearance="internal")
    assert blocked.status_code == absent.status_code == 404
    assert blocked.json()["error"]["code"] == absent.json()["error"]["code"]
    assert await rig.container.eval_dataset.list_for_tenant("tenant-a") == []
    allowed = await review(rig, feedback_id, {"decision": "approve"}, clearance="confidential")
    assert allowed.status_code == 200


async def test_review_of_a_candidate_whose_trace_is_gone_is_409(rig: ApiRig) -> None:
    feedback_id = await seed_candidate(rig)
    # Simulate a trace that went missing: drop it from the in-memory store.
    del rig.container.traces._traces[("tenant-a", "t1")]  # type: ignore[attr-defined]
    response = await review(rig, feedback_id, {"decision": "approve"})
    assert response.status_code == 409
    assert await rig.container.eval_dataset.list_for_tenant("tenant-a") == []


async def test_a_pii_correction_reaches_the_eval_set_redacted(rig: ApiRig) -> None:
    feedback_id = await seed_candidate(rig, corrected_answer="Pay to 4111 1111 1111 1111 please")
    assert (await review(rig, feedback_id, {"decision": "approve"})).status_code == 200
    (example,) = await rig.container.eval_dataset.list_for_tenant("tenant-a")
    assert "4111" not in (example.reference_answer or "")
