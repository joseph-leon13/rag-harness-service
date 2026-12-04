"""Spec item 13 over HTTP: feedback joins to the caller's own trace; corrections need review."""

from tests.api.apihelpers import HIGH_CONFIDENCE_DOC, HIGH_CONFIDENCE_QUESTION, ApiRig
from tests.fakes import auth_header

FEEDBACK = "/api/v1/feedback"


async def answered_trace(rig: ApiRig, **who: str) -> str:
    await rig.seed(HIGH_CONFIDENCE_DOC, headers=auth_header(**who))
    response = await rig.client.post(
        "/api/v1/rag/query",
        headers=auth_header(**who),
        json={"question": HIGH_CONFIDENCE_QUESTION},
    )
    trace_id = response.json()["trace_id"]
    assert trace_id
    return trace_id


async def test_rating_without_correction_has_no_candidate_state(rig: ApiRig) -> None:
    trace_id = await answered_trace(rig)
    response = await rig.client.post(
        FEEDBACK, headers=auth_header(), json={"trace_id": trace_id, "rating": "up"}
    )
    assert response.status_code == 201
    body = response.json()
    assert body["trace_id"] == trace_id
    assert body["candidate_state"] is None
    assert body["feedback_id"]


async def test_corrected_answer_is_pending_review_and_never_reaches_the_eval_set(
    rig: ApiRig,
) -> None:
    trace_id = await answered_trace(rig)
    before = await rig.container.eval_dataset.list_for_tenant("tenant-a")

    response = await rig.client.post(
        FEEDBACK,
        headers=auth_header(),
        json={
            "trace_id": trace_id,
            "rating": "down",
            "comment": "wrong period",
            "corrected_answer": "Invoices are kept for ten years.",
        },
    )
    assert response.status_code == 201
    assert response.json()["candidate_state"] == "pending_review"

    stored = await rig.container.feedback.list_for_tenant("tenant-a")
    assert [(r.trace_id, r.candidate_state.value, r.rating) for r in stored] == [
        (trace_id, "pending_review", "down")
    ]
    assert stored[0].corrected_answer == "Invoices are kept for ten years."
    after = await rig.container.eval_dataset.list_for_tenant("tenant-a")
    assert len(after) == len(before) == 0


async def test_cross_tenant_trace_is_404_and_stores_nothing(rig: ApiRig) -> None:
    trace_id = await answered_trace(rig, tenant_id="tenant-a")
    response = await rig.client.post(
        FEEDBACK,
        headers=auth_header(tenant_id="tenant-b"),
        json={"trace_id": trace_id, "rating": "down", "corrected_answer": "poison"},
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "TRACE_NOT_FOUND"
    assert await rig.container.feedback.list_for_tenant("tenant-a") == []
    assert await rig.container.feedback.list_for_tenant("tenant-b") == []


async def test_other_user_in_same_tenant_gets_the_same_404_as_a_missing_trace(
    rig: ApiRig,
) -> None:
    trace_id = await answered_trace(rig, user_id="owner")
    payload = {"rating": "down", "corrected_answer": "poison"}

    foreign = await rig.client.post(
        FEEDBACK,
        headers=auth_header(user_id="intruder"),
        json={"trace_id": trace_id, **payload},
    )
    missing = await rig.client.post(
        FEEDBACK,
        headers=auth_header(user_id="intruder"),
        json={"trace_id": "does-not-exist", **payload},
    )

    assert foreign.status_code == missing.status_code == 404
    assert foreign.json()["error"]["code"] == missing.json()["error"]["code"] == "TRACE_NOT_FOUND"
    assert foreign.json()["error"]["message"] == missing.json()["error"]["message"]
    assert foreign.json().keys() == missing.json().keys()
    assert await rig.container.feedback.list_for_tenant("tenant-a") == []


async def test_owner_can_still_give_feedback_on_their_own_trace(rig: ApiRig) -> None:
    trace_id = await answered_trace(rig, user_id="owner")
    response = await rig.client.post(
        FEEDBACK,
        headers=auth_header(user_id="owner"),
        json={"trace_id": trace_id, "rating": "up"},
    )
    assert response.status_code == 201
    stored = await rig.container.feedback.list_for_tenant("tenant-a")
    assert [(r.user_id, r.trace_id) for r in stored] == [("owner", trace_id)]


async def test_unknown_trace_is_404(rig: ApiRig) -> None:
    response = await rig.client.post(
        FEEDBACK, headers=auth_header(), json={"trace_id": "nope", "rating": "up"}
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "TRACE_NOT_FOUND"


async def test_invalid_payloads_are_422(rig: ApiRig) -> None:
    trace_id = await answered_trace(rig)
    bad_payloads = [
        {"trace_id": trace_id, "rating": "meh"},
        {"trace_id": trace_id},
        {"rating": "up"},
        {"trace_id": "", "rating": "up"},
        {"trace_id": trace_id, "rating": "up", "corrected_answer": ""},
        {"trace_id": trace_id, "rating": "up", "corrected_answer": "x" * 8001},
        {"trace_id": trace_id, "rating": "up", "comment": "x" * 2001},
        {"trace_id": trace_id, "rating": "up", "candidate_state": "approved"},
    ]
    for payload in bad_payloads:
        response = await rig.client.post(FEEDBACK, headers=auth_header(), json=payload)
        assert response.status_code == 422, payload
        assert response.json()["error"]["code"] == "VALIDATION_ERROR"
    assert await rig.container.feedback.list_for_tenant("tenant-a") == []


async def test_feedback_requires_authentication(rig: ApiRig) -> None:
    response = await rig.client.post(FEEDBACK, json={"trace_id": "x", "rating": "up"})
    assert response.status_code == 401


async def test_declined_turn_has_no_trace_to_attach_feedback_to(rig: ApiRig) -> None:
    from tests.api.apihelpers import LOW_CONFIDENCE_DOC, LOW_CONFIDENCE_QUESTION

    await rig.seed(LOW_CONFIDENCE_DOC)
    pending = await rig.client.post(
        "/api/v1/rag/query",
        headers=auth_header(),
        json={"question": LOW_CONFIDENCE_QUESTION, "thread_id": "declined"},
    )
    assert pending.json()["trace_id"] is None
    declined = await rig.client.post(
        "/api/v1/rag/threads/declined/resume", headers=auth_header(), json={"approved": False}
    )
    assert declined.json()["trace_id"] is None
