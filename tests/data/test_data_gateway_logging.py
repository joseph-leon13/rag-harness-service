"""M2: at DEBUG the HTTP stack under the SDK must not log response headers or hosts.

The OpenAI SDK runs on httpx2 / httpcore2. Their DEBUG lines (`receive_response_headers.complete`,
`connect_tcp.started host=... port=...`) carry every response header, including the Gateway's
`x-litellm-model-api-base`, which the service promises never to log. A REAL loopback server sets a
canary in that header; the real provider (no mock transport) talks to it with configure_logging
("DEBUG") in force. A control run without the quieting proves the canary would otherwise appear.
"""

import asyncio
import json
import logging

import pytest

from rag_harness_service.core.observability import QUIET_HTTP_LOGGERS, configure_logging
from rag_harness_service.gateway.client import GatewayModelProvider
from tests.fakes import make_settings
from tests.gatewaymock import SERVICE_KEY

CANARY = "http://canary-upstream.invalid:9999/v1"
CHAT_BODY = json.dumps(
    {
        "id": "c",
        "object": "chat.completion",
        "created": 1,
        "model": "m",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}
        ],
    }
).encode()


async def serve():
    async def handle(reader, writer):
        head = await reader.readuntil(b"\r\n\r\n")
        length = 0
        for line in head.split(b"\r\n"):
            if line.lower().startswith(b"content-length:"):
                length = int(line.split(b":")[1])
        await reader.readexactly(length)
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            b"x-litellm-model-api-base: " + CANARY.encode() + b"\r\n"
            b"Content-Length: "
            + str(len(CHAT_BODY)).encode()
            + b"\r\nConnection: close\r\n\r\n"
            + CHAT_BODY
        )
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1]


@pytest.fixture
def restore_logging():
    root = logging.getLogger()
    names = (
        {n for n in logging.root.manager.loggerDict if n.split(".")[0] in QUIET_HTTP_LOGGERS}
        | set(QUIET_HTTP_LOGGERS)
        | {"rag_harness_service"}
    )
    saved = {n: logging.getLogger(n).level for n in names} | {"": root.level}
    yield
    for name, level in saved.items():
        logging.getLogger(name).setLevel(level)


async def one_real_chat_call(port: int) -> None:
    settings = make_settings(
        gateway_base_url=f"http://127.0.0.1:{port}/v1", gateway_api_key=SERVICE_KEY
    )
    provider = GatewayModelProvider(settings)
    try:
        answer = await provider.chat("fast").ainvoke("hello")
    finally:
        await provider.aclose()
    assert answer.content == "hi"


async def test_debug_logging_never_shows_a_response_header_or_the_upstream(caplog, restore_logging):
    server, port = await serve()
    configure_logging("DEBUG")
    caplog.set_level(logging.DEBUG)

    await one_real_chat_call(port)
    server.close()

    assert "canary-upstream" not in caplog.text and "x-litellm-model-api-base" not in caplog.text
    assert "receive_response_headers" not in caplog.text and "connect_tcp" not in caplog.text
    assert SERVICE_KEY not in caplog.text


async def test_control_without_the_quieting_the_canary_is_logged(caplog, restore_logging):
    # Sensitivity of the test above: with the HTTP loggers at DEBUG the header does show up.
    server, port = await serve()
    caplog.set_level(logging.DEBUG)
    for name in (*QUIET_HTTP_LOGGERS, "httpcore2.http11", "httpcore2.connection"):
        logging.getLogger(name).setLevel(logging.DEBUG)

    await one_real_chat_call(port)
    server.close()

    assert "canary-upstream" in caplog.text


@pytest.mark.parametrize("level", ["DEBUG", "INFO", "WARNING"])
def test_every_http_logger_and_child_is_at_least_warning(level, restore_logging):
    # a child that already carries its own level must be overridden too
    logging.getLogger("httpcore2.http11").setLevel(logging.DEBUG)
    logging.getLogger("httpx2.custom").setLevel(logging.DEBUG)

    configure_logging(level)

    for name in ("httpx", "httpx2", "httpcore", "httpcore2", "httpcore2.http11", "httpx2.custom"):
        assert logging.getLogger(name).getEffectiveLevel() >= logging.WARNING, name
