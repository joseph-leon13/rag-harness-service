"""Spec item 11 over HTTP: every failure is the {"error": {code, message, details}} envelope."""

import pytest

from tests.api.apihelpers import (
    HIGH_CONFIDENCE_DOC,
    HIGH_CONFIDENCE_QUESTION,
    LOW_CONFIDENCE_DOC,
    LOW_CONFIDENCE_QUESTION,
    ApiRig,
)
from tests.api.conftest import RigFactory
from tests.fakes import FakeModelProvider, ScriptedChatModel, auth_header

QUERY = "/api/v1/rag/query"


def assert_envelope(response, status: int, code: str) -> dict:
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message", "details"}
    assert body["error"]["code"] == code
    assert isinstance(body["error"]["message"], str) and body["error"]["message"]
    assert isinstance(body["error"]["details"], dict)
    return body["error"]


async def post(rig: ApiRig, **body):
    return await rig.client.post(QUERY, headers=auth_header(), json=body)


async def test_query_answers_and_cites_a_retrieved_document(rig: ApiRig) -> None:
    doc_id = await rig.seed(HIGH_CONFIDENCE_DOC)
    response = await post(rig, question=HIGH_CONFIDENCE_QUESTION)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["citations"] == [doc_id]
    assert body["citations_verified"] is True
    assert body["retrieved_doc_ids"] == [doc_id]
    assert body["trace_id"]
    assert len(body["thread_id"]) == 32  # generated uuid hex, never tenant-prefixed


async def test_unknown_model_alias_is_422(rig: ApiRig) -> None:
    error = assert_envelope(
        await post(rig, question="hello", model_alias="no-such-alias"), 422, "UNKNOWN_MODEL_ALIAS"
    )
    assert error["details"] == {"alias": "no-such-alias"}
    # the allowlist is checked before anything is built or called
    assert rig.models.requested == [] and rig.chat.calls == []


async def test_a_chat_alias_the_provider_serves_but_the_service_does_not_allow_is_422(
    rig: ApiRig,
) -> None:
    # "judge" is a chat alias of the fake provider, but no setting names it as an allowed role
    error = assert_envelope(
        await post(rig, question="hello", model_alias="judge"), 422, "UNKNOWN_MODEL_ALIAS"
    )
    assert error["details"] == {"alias": "judge"}
    assert rig.models.requested == [] and rig.chat.calls == []


ALIAS_LOOKALIKES = [" smart", "smart ", "SMART", "Smart", "sm", "smart\u200b", "smart,fast"]


@pytest.mark.parametrize("alias", ALIAS_LOOKALIKES)
async def test_the_alias_allowlist_is_an_exact_match(make_rig: RigFactory, alias: str) -> None:
    # the provider serves every look-alike, so only the allowlist can refuse it
    models = FakeModelProvider(chat_aliases=("fast", "smart", alias))
    rig = await make_rig(models=models)

    error = assert_envelope(
        await post(rig, question=HIGH_CONFIDENCE_QUESTION, model_alias=alias),
        422,
        "UNKNOWN_MODEL_ALIAS",
    )

    assert error["details"] == {"alias": alias}
    assert rig.models.requested == [] and rig.chat.calls == []


async def test_embedding_alias_is_not_a_chat_alias(rig: ApiRig) -> None:
    assert_envelope(
        await post(rig, question="hello", model_alias="embed"), 422, "UNKNOWN_MODEL_ALIAS"
    )
    assert rig.models.requested == [] and rig.chat.calls == []


async def test_unknown_skill_is_422(rig: ApiRig) -> None:
    assert_envelope(await post(rig, question="hello", skill="no-such-skill"), 422, "UNKNOWN_SKILL")


async def test_path_traversal_skill_name_is_422(rig: ApiRig) -> None:
    response = await post(rig, question="hello", skill="../../etc/passwd")
    assert response.status_code == 422


async def test_request_validation_errors_use_the_envelope(rig: ApiRig) -> None:
    bad_bodies = [
        {"question": ""},
        {"question": "   "},
        {"question": "x" * 4001},
        {"question": "ok", "thread_id": "bad id"},
        {"question": "ok", "thread_id": "x" * 65},
        {"question": "ok", "unexpected": 1},
        {},
    ]
    for body in bad_bodies:
        error = assert_envelope(await post(rig, **body), 422, "VALIDATION_ERROR")
        assert error["details"]["errors"], body


async def test_validation_error_does_not_echo_the_input(rig: ApiRig) -> None:
    secret = "do not echo this 4111111111111111"
    response = await post(rig, question="ok", thread_id=secret)
    assert response.status_code == 422
    assert secret not in response.text


async def test_malformed_json_body_is_422_envelope(rig: ApiRig) -> None:
    response = await rig.client.post(
        QUERY, headers={**auth_header(), "Content-Type": "application/json"}, content=b"{not json"
    )
    assert_envelope(response, 422, "VALIDATION_ERROR")


async def test_unknown_route_uses_the_envelope(rig: ApiRig) -> None:
    assert_envelope(await rig.client.get("/api/v1/nope", headers=auth_header()), 404, "HTTP_404")


async def test_wrong_method_uses_the_envelope(rig: ApiRig) -> None:
    assert_envelope(await rig.client.get(QUERY, headers=auth_header()), 405, "HTTP_405")


async def test_query_on_awaiting_thread_is_409(rig: ApiRig) -> None:
    await rig.seed(LOW_CONFIDENCE_DOC)
    first = await post(rig, question=LOW_CONFIDENCE_QUESTION, thread_id="wait")
    assert first.json()["status"] == "awaiting_approval"
    assert_envelope(
        await post(rig, question=LOW_CONFIDENCE_QUESTION, thread_id="wait"),
        409,
        "THREAD_AWAITING_APPROVAL",
    )


async def test_resume_of_a_thread_that_is_not_awaiting_is_409(rig: ApiRig) -> None:
    await rig.seed(HIGH_CONFIDENCE_DOC)
    await post(rig, question=HIGH_CONFIDENCE_QUESTION, thread_id="done")
    response = await rig.client.post(
        "/api/v1/rag/threads/done/resume", headers=auth_header(), json={"approved": True}
    )
    assert_envelope(response, 409, "THREAD_NOT_AWAITING_APPROVAL")


async def test_resume_validation_requires_strict_boolean(rig: ApiRig) -> None:
    response = await rig.client.post(
        "/api/v1/rag/threads/t/resume", headers=auth_header(), json={"approved": "yes"}
    )
    assert_envelope(response, 422, "VALIDATION_ERROR")


async def test_model_failure_is_502_without_leaking_provider_detail(make_rig: RigFactory) -> None:
    failing = ScriptedChatModel(fail_with=RuntimeError("secret provider detail"))
    rig = await make_rig(models=FakeModelProvider(chat={"smart": failing}))
    await rig.seed(HIGH_CONFIDENCE_DOC)
    response = await post(rig, question=HIGH_CONFIDENCE_QUESTION)
    assert_envelope(response, 502, "UPSTREAM_MODEL_ERROR")
    assert "secret provider detail" not in response.text


async def test_unexpected_exception_is_500_envelope_with_no_stack(make_rig: RigFactory) -> None:
    rig = await make_rig(raise_app_exceptions=False)

    class Exploding:
        async def query(self, *args, **kwargs):
            raise RuntimeError("internal secret: /home/dev/app.py line 12")

    rig.app.state.rag = Exploding()
    response = await post(rig, question="hello")
    error = assert_envelope(response, 500, "INTERNAL_ERROR")
    assert error["message"] == "internal server error"
    assert "secret" not in response.text and "Traceback" not in response.text


async def test_401_envelope_has_www_authenticate(rig: ApiRig) -> None:
    response = await rig.client.post(QUERY, json={"question": "hello"})
    assert_envelope(response, 401, "UNAUTHENTICATED")
    assert response.headers["www-authenticate"] == "Bearer"
