"""httpx event hooks for the model clients: trace-id propagation and one log line per response.

Hooks are duck-typed on the request and response objects so they work with whichever httpx
generation the model SDK uses. Sync and async variants exist because the SDK builds both clients.
"""

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from rag_harness_service.core.observability import LOGGER_NAME, current_trace_id
from rag_harness_service.gateway.errors import CALL_ID_HEADER
from rag_harness_service.gateway.served_models import MODEL_ID_HEADER, note_response

TRACE_ID_HEADER = "x-litellm-trace-id"
DURATION_HEADER = "x-litellm-response-duration-ms"
RETRIES_HEADER = "x-litellm-attempted-retries"
FALLBACKS_HEADER = "x-litellm-attempted-fallbacks"
# Never logged: the first carries the key, the second the upstream host the Gateway chose.
FORBIDDEN_LOG_HEADERS = frozenset({"authorization", "x-litellm-model-api-base"})

_logger = logging.getLogger(f"{LOGGER_NAME}.gateway")
_MAX_VALUE_LENGTH = 64


def _safe(value: Any) -> str:
    text = "-" if value is None or value == "" else str(value)
    cleaned = "".join(ch if ch.isascii() and (ch.isalnum() or ch in "._:-") else "_" for ch in text)
    return cleaned[:_MAX_VALUE_LENGTH]


def make_request_hook() -> Callable[[Any], None]:
    """Sets x-litellm-trace-id from the active trace_scope; does nothing outside a scope."""

    def on_request(request: Any) -> None:
        trace_id = current_trace_id()
        if trace_id is not None:
            request.headers[TRACE_ID_HEADER] = trace_id

    return on_request


def make_async_request_hook() -> Callable[[Any], Awaitable[None]]:
    sync_hook = make_request_hook()

    async def on_request(request: Any) -> None:
        sync_hook(request)

    return on_request


def make_response_hook(logger: logging.Logger | None = None) -> Callable[[Any], None]:
    """Logs one `gateway_call` line per response: DEBUG below 400, WARNING at 400 and above."""
    log = logger or _logger

    def on_response(response: Any) -> None:
        status = response.status_code
        headers = response.headers
        note_response(status, headers)  # before the log-level check: recording is not logging
        level = logging.WARNING if status >= 400 else logging.DEBUG
        if not log.isEnabledFor(level):
            return
        log.log(
            level,
            "gateway_call status=%s call_id=%s model_id=%s duration_ms=%s retries=%s fallbacks=%s",
            _safe(status),
            _safe(headers.get(CALL_ID_HEADER)),
            _safe(headers.get(MODEL_ID_HEADER)),
            _safe(headers.get(DURATION_HEADER)),
            _safe(headers.get(RETRIES_HEADER)),
            _safe(headers.get(FALLBACKS_HEADER)),
        )

    return on_response


def make_async_response_hook(
    logger: logging.Logger | None = None,
) -> Callable[[Any], Awaitable[None]]:
    sync_hook = make_response_hook(logger)

    async def on_response(response: Any) -> None:
        sync_hook(response)

    return on_response
