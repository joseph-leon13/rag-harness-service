"""Authorization gaps, demonstrated through the public API on the memory backend.

Each `xfail(strict=True)` test asserts the DESIRED behaviour, fails today for the stated reason, and
becomes a normal test in the change that closes the gap (strict: an unexpected pass is an error, so
nobody forgets to remove the marker). Three kinds of case sit around them:

- tests that pin today's behaviour on purpose and are labelled as such (they must be rewritten when
  the gap closes);
- a documented accepted residual (an explicit document id still reveals existence with a 409);
- one gap that cannot be driven without a clock seam in the source, kept as a skip with the reason.

The gaps ("stale authority" = state stored under old authority and served under new):
- a stored thread keeps serving text from documents the caller can no longer read;
- the review queue authorizes from one turn's denormalised classification;
- a hidden document and a missing one differ in their error bodies;
- re-ingest and default ids reveal that a hidden document exists;
- any tenant admin can change process-global flags.
"""

from datetime import UTC, datetime

import pytest
from langchain_core.messages import BaseMessage

from rag_harness_service.core.security.identity import Classification
from tests.api.apihelpers import (
    HIGH_CONFIDENCE_DOC,
    HIGH_CONFIDENCE_QUESTION,
    LOW_CONFIDENCE_DOC,
    LOW_CONFIDENCE_QUESTION,
    ApiRig,
)
from tests.authz import authzgap_helpers as fixtures
from tests.contract.test_contract_records import make_trace
from tests.fakes import ScriptedChatModel, auth_header

make_rig = fixtures.make_rig  # the API app-rig fixtures, registered here under their own names
rig = fixtures.rig

API = "/api/v1"
DOCS = f"{API}/rag/documents"
THREADS = f"{API}/rag/threads"
FEEDBACK = f"{API}/feedback"
CANDIDATES = f"{FEEDBACK}/candidates"
FLAGS = f"{API}/flags"

OWNER_LOW = {"user_id": "alice", "clearance": "internal"}
OWNER_HIGH = {"user_id": "alice", "clearance": "confidential"}

LEAK_MARKER = "zzleakmarker"
LEAKY_DOC = b"quarterly budget forecast lists restricted revenue figures"
LEAKY_QUESTION = "what does quarterly budget forecast list"
PLAIN_DOC = b"vacation policy grants twenty five days of leave"
PLAIN_QUESTION = "how many days of leave does vacation policy grant"


def gap(reason: str):
    return pytest.mark.xfail(strict=True, reason=reason)


def _text(message: BaseMessage) -> str:
    content = message.content
    return content if isinstance(content, str) else str(content)


def leaky_responder(messages: list[BaseMessage]) -> str:
    """Answers the budget question with a marker so a leak into a later prompt is detectable."""
    if "quarterly budget" in _text(messages[-1]):
        return f"{LEAK_MARKER} the budget answer"
    return "an answer about leave"


async def ask(rig: ApiRig, question: str, thread_id: str, **who):
    return await rig.client.post(
        f"{API}/rag/query",
        headers=auth_header(**who),
        json={"question": question, "thread_id": thread_id},
    )


async def ingest(rig: ApiRig, content: bytes, classification: str = "internal", **who) -> str:
    response = await rig.ingest(content, headers=auth_header(**who), classification=classification)
    assert response.status_code == 202, response.text
    return response.json()["doc_id"]


async def make_unreadable(rig: ApiRig, doc_id: str, how: str) -> None:
    """Reclassify up (owner with higher clearance) or delete, so the low-clearance caller of the
    same user id can no longer read the document."""
    if how == "reclassified":
        response = await rig.client.patch(
            f"{DOCS}/{doc_id}",
            headers=auth_header(**OWNER_HIGH),
            json={"classification": "confidential"},
        )
    else:
        response = await rig.client.delete(f"{DOCS}/{doc_id}", headers=auth_header(**OWNER_HIGH))
    assert response.status_code in (200, 204), response.text


async def checkpoint_with_next(rig: ApiRig, thread_id: str, node: str) -> str:
    listing = await rig.client.get(
        f"{THREADS}/{thread_id}/checkpoints", headers=auth_header(**OWNER_LOW)
    )
    assert listing.status_code == 200, listing.text
    return next(
        c["checkpoint_id"] for c in listing.json()["checkpoints"] if c["next_nodes"] == [node]
    )


def assert_thread_stale(response) -> None:
    assert response.status_code == 409, response.text
    assert response.json()["error"]["code"] == "THREAD_STALE"


# --- resuming an awaiting thread ------------------------------------------------------

STALE_RESUME = (
    "resume answers from the chunks stored in the checkpoint, so it returns 200 under authority "
    "the caller no longer holds instead of 409 THREAD_STALE"
)


@pytest.mark.parametrize("approved", [True, False], ids=["approve", "decline"])
@pytest.mark.parametrize("how", ["reclassified", "deleted"])
@gap(STALE_RESUME)
async def test_resume_after_the_source_became_unreadable_is_a_stale_thread(
    rig: ApiRig, how: str, approved: bool
) -> None:
    doc_id = await ingest(rig, LOW_CONFIDENCE_DOC, **OWNER_LOW)
    first = await ask(rig, LOW_CONFIDENCE_QUESTION, "stale-resume", **OWNER_LOW)
    assert first.json()["status"] == "awaiting_approval"
    await make_unreadable(rig, doc_id, how)

    resumed = await rig.client.post(
        f"{THREADS}/stale-resume/resume",
        headers=auth_header(**OWNER_LOW),
        json={"approved": approved},
    )

    assert_thread_stale(resumed)


# --- rewind replay from a stored checkpoint --------------------------------------------


@pytest.mark.parametrize("how", ["reclassified", "deleted"])
@gap("replay re-runs synthesize on the stored chunks and answers 200 instead of 409 THREAD_STALE")
async def test_replay_into_synthesize_after_the_source_became_unreadable_is_stale(
    rig: ApiRig, how: str
) -> None:
    doc_id = await ingest(rig, HIGH_CONFIDENCE_DOC, **OWNER_LOW)
    answered = await ask(rig, HIGH_CONFIDENCE_QUESTION, "stale-synth", **OWNER_LOW)
    assert answered.json()["status"] == "answered"
    checkpoint = await checkpoint_with_next(rig, "stale-synth", "synthesize")
    await make_unreadable(rig, doc_id, how)

    replay = await rig.client.post(
        f"{THREADS}/stale-synth/rewind",
        headers=auth_header(**OWNER_LOW),
        json={"checkpoint_id": checkpoint},
    )

    assert_thread_stale(replay)


@pytest.mark.parametrize("how", ["reclassified", "deleted"])
@gap("replay into approval re-issues the stored snippets (200 awaiting_approval), not 409")
async def test_replay_into_approval_after_the_source_became_unreadable_is_stale(
    rig: ApiRig, how: str
) -> None:
    doc_id = await ingest(rig, LOW_CONFIDENCE_DOC, **OWNER_LOW)
    first = await ask(rig, LOW_CONFIDENCE_QUESTION, "stale-appr", **OWNER_LOW)
    assert first.json()["status"] == "awaiting_approval"
    declined = await rig.client.post(
        f"{THREADS}/stale-appr/resume", headers=auth_header(**OWNER_LOW), json={"approved": False}
    )
    assert declined.status_code == 200, declined.text
    checkpoint = await checkpoint_with_next(rig, "stale-appr", "approval")
    await make_unreadable(rig, doc_id, how)

    replay = await rig.client.post(
        f"{THREADS}/stale-appr/rewind",
        headers=auth_header(**OWNER_LOW),
        json={"checkpoint_id": checkpoint},
    )

    assert_thread_stale(replay)


# --- thread history from an earlier, now-unreadable answer -----------------------------


async def _thread_with_history_from_a_document_that_then_became_unreadable(
    make_rig, how: str
) -> tuple[ApiRig, ScriptedChatModel, str]:
    chat = ScriptedChatModel(responder=leaky_responder)
    rig = await make_rig(chat=chat)
    leaky_id = await ingest(rig, LEAKY_DOC, **OWNER_LOW)
    await ingest(rig, PLAIN_DOC, **OWNER_LOW)  # stays readable, so turn 2 still reaches the model
    first = await ask(rig, LEAKY_QUESTION, "stale-history", **OWNER_LOW)
    assert first.json()["status"] == "answered"
    await make_unreadable(rig, leaky_id, how)
    return rig, chat, leaky_id


@pytest.mark.parametrize("how", ["reclassified", "deleted"])
@gap("a new turn is answered (200) on a thread whose history cites a document now unreadable")
async def test_new_query_on_a_thread_whose_history_cites_an_unreadable_document_is_stale(
    make_rig, how: str
) -> None:
    rig, _chat, _ = await _thread_with_history_from_a_document_that_then_became_unreadable(
        make_rig, how
    )

    second = await ask(rig, PLAIN_QUESTION, "stale-history", **OWNER_LOW)

    assert_thread_stale(second)


async def test_today_the_prior_answer_text_reaches_the_model_prompt(make_rig) -> None:
    """Pins TODAY's behaviour: after the source became unreadable, the earlier answer (written from
    that source) is still sent to the chat model as history on the next turn. When the gap closes
    this test is replaced by the stale-thread assertion above."""
    rig, chat, _ = await _thread_with_history_from_a_document_that_then_became_unreadable(
        make_rig, "reclassified"
    )
    calls_before = len(chat.calls)

    second = await ask(rig, PLAIN_QUESTION, "stale-history", **OWNER_LOW)

    assert second.status_code == 200, second.text
    prompts = chat.calls[calls_before:]
    assert prompts, "the second turn must have reached the chat model"
    assert any(LEAK_MARKER in _text(message) for call in prompts for message in call)


# --- the review queue judges one turn's stored classification --------------------------


async def _submit_correction(rig: ApiRig, trace_id: str, **who) -> str:
    response = await rig.client.post(
        FEEDBACK,
        headers=auth_header(**who),
        json={
            "trace_id": trace_id,
            "rating": "down",
            "comment": "wrong",
            "corrected_answer": "a corrected answer",
        },
    )
    assert response.status_code == 201, response.text
    return response.json()["feedback_id"]


def reviewer(clearance: str = "internal") -> dict[str, str]:
    return auth_header(user_id="reviewer", clearance=clearance, roles=["admin"])


async def _listed(rig: ApiRig, feedback_id: str, clearance: str) -> bool:
    listing = await rig.client.get(CANDIDATES, headers=reviewer(clearance))
    assert listing.status_code == 200, listing.text
    return feedback_id in [c["feedback_id"] for c in listing.json()["candidates"]]


async def _assert_hidden_from_internal_but_not_restricted(rig: ApiRig, feedback_id: str) -> None:
    """Positive control: a reviewer who can read every source still sees the candidate, so an
    empty list for an unrelated reason cannot satisfy the assertion."""
    assert await _listed(rig, feedback_id, "restricted")
    assert not await _listed(rig, feedback_id, "internal")
    decision = await rig.client.post(
        f"{CANDIDATES}/{feedback_id}/review", headers=reviewer(), json={"decision": "approve"}
    )
    assert decision.status_code == 404, decision.text


@gap("the queue judges the latest turn's own classification and ignores earlier cited sources")
async def test_review_hides_a_candidate_when_an_earlier_turn_of_its_thread_cited_an_unreadable_doc(
    rig: ApiRig,
) -> None:
    carol = {"user_id": "carol", "clearance": "restricted"}
    restricted_id = await ingest(rig, LEAKY_DOC, "restricted", **carol)
    internal_id = await ingest(rig, PLAIN_DOC, "internal", **carol)
    # The two turns are saved directly (the tiny corpus retrieves every document on every query, so
    # a real turn cannot be made to cite only one): turn 1 cited the restricted document, turn 2
    # on the same thread cited only the internal one.
    for trace_id, doc_id, level, minute in (
        ("turn-1", restricted_id, Classification.RESTRICTED, 0),
        ("turn-2", internal_id, Classification.INTERNAL, 1),
    ):
        await rig.container.traces.save(
            make_trace(
                trace_id,
                thread_id="review-thread",
                user_id="carol",
                retrieved_doc_ids=(doc_id,),
                max_classification=level,
                created_at=datetime(2026, 3, 1, 0, minute, tzinfo=UTC),
            )
        )
    feedback_id = await _submit_correction(rig, "turn-2", **carol)

    await _assert_hidden_from_internal_but_not_restricted(rig, feedback_id)


@gap(
    "the queue trusts the classification copied into the trace, which does not follow a reclassify"
)
async def test_review_hides_a_candidate_whose_source_was_reclassified_up_after_the_trace(
    rig: ApiRig,
) -> None:
    doc_id = await ingest(rig, HIGH_CONFIDENCE_DOC, **OWNER_LOW)
    answered = await ask(rig, HIGH_CONFIDENCE_QUESTION, "review-reclass", **OWNER_LOW)
    assert answered.json()["status"] == "answered"
    feedback_id = await _submit_correction(rig, answered.json()["trace_id"], **OWNER_LOW)
    assert await _listed(rig, feedback_id, "internal")  # readable before the reclassify
    await make_unreadable(rig, doc_id, "reclassified")

    await _assert_hidden_from_internal_but_not_restricted(rig, feedback_id)


# --- a resumed ingest job after the submitter's token expired --------------------------


@pytest.mark.skip(
    reason="cannot be driven without a source change: the stored upload keeps only clearance and "
    "roles (no token expiry), and the ingestion service has no clock seam to advance"
)
async def test_resumed_ingest_job_after_the_token_expired_is_refused() -> None:
    raise AssertionError("see the skip reason")


# --- DELETE and PATCH: a hidden document answers like a missing one -----------------------


async def _hidden_and_missing_bodies(rig: ApiRig, method: str):
    carol = {"user_id": "carol", "clearance": "restricted"}
    doc_id = await ingest(rig, HIGH_CONFIDENCE_DOC, "restricted", **carol)
    kwargs = {"json": {"classification": "public"}} if method == "patch" else {}
    call = getattr(rig.client, method)
    hidden = await call(f"{DOCS}/{doc_id}", headers=auth_header(user_id="alice"), **kwargs)
    # same-length id, so only the document's existence differs
    missing_id = "0" * len(doc_id)
    missing = await call(f"{DOCS}/{missing_id}", headers=auth_header(user_id="alice"), **kwargs)
    return doc_id, missing_id, hidden, missing


def _normalised(response, doc_id: str, other_id: str) -> tuple[int, dict]:
    """The body with the requested id masked, so only a structural difference remains."""
    text = response.text.replace(doc_id, "<ID>").replace(other_id, "<ID>")
    return response.status_code, text


@pytest.mark.parametrize("method", ["delete", "patch"])
@gap("hidden returns `details: {}` while missing returns `details: {doc_id: ...}`")
async def test_hidden_and_missing_documents_return_the_same_body_on_delete_and_patch(
    rig: ApiRig, method: str
) -> None:
    doc_id, missing_id, hidden, missing = await _hidden_and_missing_bodies(rig, method)

    assert hidden.status_code == missing.status_code == 404
    assert _normalised(hidden, doc_id, missing_id) == _normalised(missing, doc_id, missing_id)
    assert hidden.json()["error"]["details"].keys() == missing.json()["error"]["details"].keys()


# --- re-ingest conflict text, sync versus async -------------------------------------


async def _sync_conflict(rig: ApiRig) -> tuple[str, str]:
    carol = {"user_id": "carol", "clearance": "restricted"}
    doc_id = await ingest(rig, HIGH_CONFIDENCE_DOC, "restricted", **carol)
    response = await rig.ingest(b"other bytes", headers=auth_header(user_id="alice"), doc_id=doc_id)
    assert response.status_code == 409, response.text
    return doc_id, response.json()


async def _async_conflict_text(rig: ApiRig, doc_id: str) -> str:
    """Drive the job's own replace guard. The submit-time pre-check is made to see 'no document'
    once, which is exactly what a concurrent writer racing the pre-check produces."""
    vectors = rig.container.vectors
    real_get = vectors.get_document
    calls = {"n": 0}

    async def get_document_once_missing(tenant_id: str, wanted: str):
        calls["n"] += 1
        return None if calls["n"] == 1 else await real_get(tenant_id, wanted)

    vectors.get_document = get_document_once_missing  # type: ignore[method-assign]
    try:
        response = await rig.ingest(
            b"other bytes", headers=auth_header(user_id="alice"), doc_id=doc_id
        )
    finally:
        vectors.get_document = real_get  # type: ignore[method-assign]
    assert response.status_code == 202, response.text
    job = await rig.client.get(
        f"{API}/rag/ingest/{response.json()['job_id']}", headers=auth_header(user_id="alice")
    )
    assert job.json()["status"] == "failed", job.text
    return job.json()["error"]


async def test_async_job_conflict_text_equals_the_sync_conflict(rig: ApiRig) -> None:
    """Holds today, so this is a regular test: a job that loses the replace guard to a
    hidden document fails with the same code and message as the sync 409, as `CODE: message`."""
    doc_id, sync_body = await _sync_conflict(rig)
    sync_error = sync_body["error"]

    job_error = await _async_conflict_text(rig, doc_id)

    assert job_error == f"{sync_error['code']}: {sync_error['message']}"


async def test_explicit_id_reuse_still_returns_409_accepted_residual(rig: ApiRig) -> None:
    """Accepted residual, pinned on purpose: a caller who must be refused a collision on an
    explicit doc_id necessarily learns that the id is taken, even when the owner is hidden from
    them. The body is fixed text that reveals nothing else (no classification, no owner)."""
    doc_id, body = await _sync_conflict(rig)

    assert body["error"]["code"] == "CONFLICT"
    assert body["error"]["message"] == "doc_id is not available"
    assert "restricted" not in str(body).lower() and "carol" not in str(body).lower()


# --- the default doc id must not confirm a file the caller cannot read -----------------


@gap("the default doc_id is a content hash, identical for the same bytes from any user")
async def test_default_doc_id_of_the_same_bytes_differs_between_two_users_of_one_tenant(
    rig: ApiRig,
) -> None:
    first = await ingest(rig, HIGH_CONFIDENCE_DOC, user_id="alice")

    second = await rig.ingest(HIGH_CONFIDENCE_DOC, headers=auth_header(user_id="dave"))

    # today the second user collides with the first user's id and is refused (403)
    assert second.status_code == 202, second.text
    assert second.json()["doc_id"] != first


# --- platform flags need a platform role ------------------------------------------------


@gap("a tenant `admin` token toggles process-global flags (200), no platform role is required")
async def test_tenant_admin_cannot_toggle_a_global_flag(rig: ApiRig) -> None:
    response = await rig.client.put(
        f"{FLAGS}/llm_judge", headers=auth_header(roles=["admin"]), json={"enabled": False}
    )

    assert response.status_code == 403, response.text
    assert response.json()["error"]["code"] == "FORBIDDEN"


@gap("a lower-clearance caller is refused (409) on bytes a restricted user uploaded")
async def test_default_doc_id_does_not_reveal_a_file_the_caller_cannot_read(rig: ApiRig) -> None:
    carol = auth_header(user_id="carol", clearance="restricted")
    restricted = await rig.ingest(HIGH_CONFIDENCE_DOC, headers=carol, classification="restricted")
    assert restricted.status_code == 202, restricted.text
    low = auth_header(user_id="dave", clearance="internal")
    control = await rig.ingest(b"bytes nobody uploaded before", headers=low)
    assert control.status_code == 202, control.text  # positive control: a new file is accepted

    same_bytes = await rig.ingest(HIGH_CONFIDENCE_DOC, headers=low)

    assert same_bytes.status_code == 202, same_bytes.text
    assert same_bytes.json()["doc_id"] != restricted.json()["doc_id"]
