"""Spec item 8 over HTTP: SSE framing, token events from synthesis only, interrupt and error."""

from rag_harness_service.api.sse import encode_event
from rag_harness_service.models.domain import TurnStatus
from rag_harness_service.schemas.rag import QueryResponse
from rag_harness_service.services.contracts import (
    ErrorEvent,
    FinalEvent,
    InterruptEvent,
    TokenEvent,
)
from tests.api.apihelpers import (
    HIGH_CONFIDENCE_DOC,
    HIGH_CONFIDENCE_QUESTION,
    LOW_CONFIDENCE_DOC,
    LOW_CONFIDENCE_QUESTION,
    ApiRig,
    parse_sse,
)
from tests.fakes import FakeModelProvider, ScriptedChatModel, auth_header

STREAM_URL = "/api/v1/rag/query/stream"


async def stream(rig: ApiRig, question: str, thread_id: str = "s1", **body):
    return await rig.client.post(
        STREAM_URL,
        headers=auth_header(),
        json={"question": question, "thread_id": thread_id, **body},
    )


def test_encode_event_framing_is_exact() -> None:
    assert encode_event(TokenEvent(text="hi\nthere")) == (
        'event: token\ndata: {"text": "hi\\nthere"}\n\n'
    )
    assert (
        encode_event(ErrorEvent(code="X", message="m"))
        == 'event: error\ndata: {"code": "X", "message": "m"}\n\n'
    )
    interrupt = encode_event(InterruptEvent(thread_id="t", payload={"kind": "k"}))
    assert interrupt == 'event: interrupt\ndata: {"thread_id": "t", "payload": {"kind": "k"}}\n\n'


def test_final_event_serialises_the_response_in_json_mode() -> None:
    response = QueryResponse(thread_id="t", trace_id="x", status=TurnStatus.ANSWERED, answer="aé")
    frame = encode_event(FinalEvent(response=response))
    ((name, data),) = parse_sse(frame)
    assert name == "final"
    assert data["status"] == "answered"  # enum value, not "TurnStatus.ANSWERED"
    assert data["answer"] == "aé"
    assert "\n" not in frame.split("data: ", 1)[1].rstrip("\n")


async def test_stream_headers_and_event_order(rig: ApiRig) -> None:
    await rig.seed(HIGH_CONFIDENCE_DOC)
    response = await stream(rig, HIGH_CONFIDENCE_QUESTION)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"

    frames = parse_sse(response.text)
    names = [name for name, _ in frames]
    assert names[-1] == "final"
    assert names.count("final") == 1
    assert set(names[:-1]) == {"token"}
    assert len(names) > 2  # the fake streams word by word


async def test_tokens_join_to_the_final_answer_exactly(rig: ApiRig) -> None:
    doc_id = await rig.seed(HIGH_CONFIDENCE_DOC)
    frames = parse_sse((await stream(rig, HIGH_CONFIDENCE_QUESTION)).text)
    tokens = "".join(data["text"] for name, data in frames if name == "token")
    final = frames[-1][1]
    assert tokens == final["answer"]
    assert final["status"] == "answered"
    assert final["thread_id"] == "s1"
    assert final["citations"] == [doc_id]
    assert final["citations_verified"] is True


async def test_interrupt_event_carries_payload_and_no_final(rig: ApiRig) -> None:
    await rig.seed(LOW_CONFIDENCE_DOC)
    frames = parse_sse((await stream(rig, LOW_CONFIDENCE_QUESTION, "s-hitl")).text)
    names = [name for name, _ in frames]
    assert names == ["interrupt"]
    payload = frames[0][1]["payload"]
    assert frames[0][1]["thread_id"] == "s-hitl"
    assert payload["kind"] == "low_confidence_review"
    assert payload["confidence"] < payload["threshold"]


async def test_stream_then_resume_completes_the_thread(rig: ApiRig) -> None:
    await rig.seed(LOW_CONFIDENCE_DOC)
    await stream(rig, LOW_CONFIDENCE_QUESTION, "s-resume")
    resumed = await rig.client.post(
        "/api/v1/rag/threads/s-resume/resume", headers=auth_header(), json={"approved": True}
    )
    assert resumed.status_code == 200
    assert resumed.json()["status"] == "answered"


async def test_model_failure_is_an_error_event_not_a_broken_stream(make_rig) -> None:
    failing = ScriptedChatModel(fail_with=RuntimeError("provider exploded"))
    rig = await make_rig(models=FakeModelProvider(chat={"smart": failing}))
    await rig.seed(HIGH_CONFIDENCE_DOC)

    response = await stream(rig, HIGH_CONFIDENCE_QUESTION)
    assert response.status_code == 200  # the failure happened after the first byte
    frames = parse_sse(response.text)
    assert [name for name, _ in frames][-1] == "error"
    assert frames[-1][1]["code"] == "UPSTREAM_MODEL_ERROR"
    assert "final" not in [name for name, _ in frames]
    assert "provider exploded" not in response.text


async def test_unknown_alias_is_a_real_http_422_before_any_stream_byte(rig: ApiRig) -> None:
    response = await stream(rig, "hello", model_alias="no-such-alias")
    assert response.status_code == 422
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["error"]["code"] == "UNKNOWN_MODEL_ALIAS"


async def test_unknown_skill_is_a_real_http_422(rig: ApiRig) -> None:
    response = await stream(rig, "hello", skill="no-such-skill")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "UNKNOWN_SKILL"


async def test_stream_on_awaiting_thread_is_a_real_http_409(rig: ApiRig) -> None:
    await rig.seed(LOW_CONFIDENCE_DOC)
    await stream(rig, LOW_CONFIDENCE_QUESTION, "s-wait")
    response = await stream(rig, LOW_CONFIDENCE_QUESTION, "s-wait")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "THREAD_AWAITING_APPROVAL"


async def test_stream_requires_authentication(rig: ApiRig) -> None:
    response = await rig.client.post(STREAM_URL, json={"question": "hi"})
    assert response.status_code == 401
    assert response.headers["content-type"].startswith("application/json")


async def test_stream_validation_error_is_json_422(rig: ApiRig) -> None:
    response = await rig.client.post(STREAM_URL, headers=auth_header(), json={"question": "  "})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"
