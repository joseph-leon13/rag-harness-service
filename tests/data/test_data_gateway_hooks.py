"""Request and response hooks: trace-id header scoping and log redaction."""

import asyncio
import logging
import types

import httpx
import pytest

from rag_harness_service.core.observability import trace_scope
from rag_harness_service.gateway import hooks
from rag_harness_service.gateway.hooks import (
    FORBIDDEN_LOG_HEADERS,
    TRACE_ID_HEADER,
    make_async_request_hook,
    make_async_response_hook,
    make_request_hook,
    make_response_hook,
)
from rag_harness_service.gateway.preflight import VERSION_HEADER

GATEWAY_LOGGER = "rag_harness_service.gateway"  # other tests leave a parent level behind
KEY = "sk-secret-service-key-123"
API_BASE = "https://upstream.internal.example/v1"


def request():
    return httpx.Request("POST", "http://gateway:4000/v1/embeddings")


def response(status=200, **headers):
    return httpx.Response(status, headers=headers, request=request())


def gateway_lines(caplog):
    return [r for r in caplog.records if r.name == "rag_harness_service.gateway"]


def test_request_hook_adds_no_header_outside_a_scope():
    req = request()

    make_request_hook()(req)

    assert TRACE_ID_HEADER not in req.headers


def test_request_hook_sets_the_header_only_inside_a_scope():
    hook = make_request_hook()
    inside, after = request(), request()

    with trace_scope("turn-1"):
        hook(inside)
    hook(after)

    assert inside.headers[TRACE_ID_HEADER] == "turn-1"
    assert TRACE_ID_HEADER not in after.headers


def test_request_hook_value_is_the_sanitized_id():
    req = request()

    with trace_scope("a b\r\nx-evil: 1"):
        make_request_hook()(req)

    assert req.headers[TRACE_ID_HEADER] == "a_b__x-evil:_1"


async def test_trace_id_survives_to_thread_and_tasks_created_in_scope():
    hook = make_request_hook()

    def in_thread():
        req = request()
        hook(req)
        return req.headers.get(TRACE_ID_HEADER)

    async def in_task():
        req = request()
        await make_async_request_hook()(req)
        return req.headers.get(TRACE_ID_HEADER)

    with trace_scope("job-7"):
        task = asyncio.create_task(in_task())
        threaded = await asyncio.to_thread(in_thread)
        tasked = await task

    assert threaded == "job-7"
    assert tasked == "job-7"
    # A task created after the scope closed carries nothing.
    assert await asyncio.create_task(in_task()) is None


async def test_hook_wired_into_a_real_client_scopes_the_header():
    seen: list[str | None] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.headers.get(TRACE_ID_HEADER))
        return httpx.Response(200)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        event_hooks={"request": [make_async_request_hook()]},
    ) as client:
        await client.post("http://gateway:4000/v1/x")
        with trace_scope("t-1"):
            await client.post("http://gateway:4000/v1/x")

    assert seen == [None, "t-1"]


@pytest.mark.parametrize(
    ("status", "level"),
    [
        (200, logging.DEBUG),
        (204, logging.DEBUG),
        (400, logging.WARNING),
        (401, logging.WARNING),
        (429, logging.WARNING),
        (503, logging.WARNING),
    ],
)
def test_response_hook_levels(status, level, caplog):
    caplog.set_level(logging.DEBUG, logger=GATEWAY_LOGGER)

    make_response_hook()(response(status, **{"x-litellm-call-id": "c-1"}))

    (record,) = gateway_lines(caplog)
    assert record.levelno == level
    assert f"status={status}" in record.getMessage()


def test_response_hook_logs_call_id_duration_retries_and_fallbacks(caplog):
    caplog.set_level(logging.DEBUG, logger=GATEWAY_LOGGER)

    make_response_hook()(
        response(
            200,
            **{
                "x-litellm-call-id": "c-1",
                "x-litellm-response-duration-ms": "123.4",
                "x-litellm-attempted-retries": "2",
                "x-litellm-attempted-fallbacks": "1",
            },
        )
    )

    text = caplog.text
    assert "call_id=c-1" in text and "duration_ms=123.4" in text
    assert "retries=2" in text and "fallbacks=1" in text


def test_response_hook_never_logs_authorization_or_upstream_base(caplog):
    caplog.set_level(logging.DEBUG, logger=GATEWAY_LOGGER)
    headers = {
        "authorization": f"Bearer {KEY}",
        "x-litellm-model-api-base": API_BASE,
        "x-litellm-call-id": "c-1",
    }
    for status in (200, 401, 500):
        make_response_hook()(response(status, **headers))
        asyncio.run(make_async_response_hook()(response(status, **headers)))

    assert len(gateway_lines(caplog)) == 6
    for needle in (KEY, "Bearer", API_BASE, "upstream.internal", "authorization", "api-base"):
        assert needle.lower() not in caplog.text.lower()


def test_forbidden_header_names_are_pinned():
    assert FORBIDDEN_LOG_HEADERS == {"authorization", "x-litellm-model-api-base"}
    source = open(hooks.__file__).read().split("FORBIDDEN_LOG_HEADERS")[-1]
    assert "headers.items" not in source and "dict(headers" not in source


def test_hostile_header_values_are_cleaned_to_the_exact_safe_text(caplog):
    caplog.set_level(logging.DEBUG, logger=GATEWAY_LOGGER)
    hostile = types.SimpleNamespace(
        status_code=200,
        headers={"x-litellm-call-id": "a\nb\rc\u00e9 d%s" + "z" * 300},
    )

    make_response_hook()(hostile)

    (record,) = gateway_lines(caplog)
    message = record.getMessage()
    assert f"call_id=a_b_c__d_s{'z' * 54} duration_ms=-" in message  # value capped at 64 characters
    assert "\n" not in message and "\r" not in message and message.isascii()


def test_header_name_literals_are_pinned():
    assert TRACE_ID_HEADER == "x-litellm-trace-id"
    assert hooks.CALL_ID_HEADER == "x-litellm-call-id"
    assert hooks.DURATION_HEADER == "x-litellm-response-duration-ms"
    assert hooks.RETRIES_HEADER == "x-litellm-attempted-retries"
    assert hooks.FALLBACKS_HEADER == "x-litellm-attempted-fallbacks"
    assert FORBIDDEN_LOG_HEADERS == frozenset({"authorization", "x-litellm-model-api-base"})
    assert VERSION_HEADER == "x-litellm-version"


def test_call_id_header_has_one_definition():
    from rag_harness_service.gateway import errors

    assert hooks.CALL_ID_HEADER is errors.CALL_ID_HEADER
    assert 'CALL_ID_HEADER = "' not in open(hooks.__file__).read()


def test_missing_headers_log_dashes(caplog):
    caplog.set_level(logging.DEBUG, logger=GATEWAY_LOGGER)

    make_response_hook()(response(200))

    assert "call_id=- duration_ms=- retries=- fallbacks=-" in caplog.text


def test_debug_line_is_skipped_when_debug_disabled(caplog):
    caplog.set_level(logging.INFO, logger=GATEWAY_LOGGER)

    make_response_hook()(response(200))
    make_response_hook()(response(500))

    assert [r.levelno for r in gateway_lines(caplog)] == [logging.WARNING]


def test_custom_logger_is_used():
    records: list[logging.LogRecord] = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record)

    custom = logging.getLogger("tests.custom.hooks")
    custom.setLevel(logging.DEBUG)
    custom.addHandler(Capture())

    make_response_hook(custom)(response(200))

    assert [r.name for r in records] == ["tests.custom.hooks"]
