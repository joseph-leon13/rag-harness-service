"""Logging and span helpers."""

import logging
import re
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

LOGGER_NAME = "rag_harness_service"
_logger = logging.getLogger(f"{LOGGER_NAME}.span")
# HTTP libraries log "HTTP Request: POST <full url>" at INFO on every call: the Gateway URL (and,
# with a misconfigured URL, anything in it) would land in every log. WARNING keeps their real
# problems and drops the per-call line; the service logs its own `gateway_call` line.
# httpx2/httpcore2 are what the OpenAI SDK really runs on; their DEBUG lines carry response headers
# (including the Gateway's x-litellm-model-api-base) and connect host/port.
QUIET_HTTP_LOGGERS = ("httpx", "httpx2", "httpcore", "httpcore2")


def configure_logging(level: str = "INFO") -> None:
    numeric = logging.getLevelName(level.upper())
    if not isinstance(numeric, int):
        raise ValueError(f"unknown log level: {level!r}")
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger(LOGGER_NAME).setLevel(numeric)
    root.setLevel(numeric)
    quiet = max(numeric, logging.WARNING)
    # By prefix: a child logger that already carries its own level would otherwise stay loud.
    names = set(QUIET_HTTP_LOGGERS) | {
        name
        for name in list(logging.root.manager.loggerDict)
        if name.split(".")[0] in QUIET_HTTP_LOGGERS
    }
    for name in names:
        logging.getLogger(name).setLevel(quiet)


@contextmanager
def log_span(name: str, **attributes: Any) -> Iterator[dict[str, Any]]:
    """Logs start/end with duration_ms + attributes (caller may add keys to the yielded dict),
    logs error with exc type, ALWAYS re-raises."""
    span_attributes: dict[str, Any] = dict(attributes)
    started = time.perf_counter()
    _logger.info("span_start name=%s attributes=%s", name, span_attributes)
    try:
        yield span_attributes
    except BaseException as exc:
        duration_ms = (time.perf_counter() - started) * 1000
        _logger.error(
            "span_error name=%s exc_type=%s duration_ms=%.2f attributes=%s",
            name,
            type(exc).__name__,
            duration_ms,
            span_attributes,
        )
        raise
    duration_ms = (time.perf_counter() - started) * 1000
    _logger.info(
        "span_end name=%s duration_ms=%.2f attributes=%s", name, duration_ms, span_attributes
    )


def new_trace_id() -> str:
    return uuid.uuid4().hex


# The trace id travels to the model Gateway as an HTTP header, so it is restricted to a charset that
# cannot carry header syntax and is bounded in length.
TRACE_ID_MAX_LENGTH = 128
_TRACE_ID_DISALLOWED = re.compile(r"[^A-Za-z0-9._:-]")
_current_trace_id: ContextVar[str | None] = ContextVar("rag_harness_trace_id", default=None)


def sanitize_trace_id(raw: str) -> str:
    """Replaces every character outside [A-Za-z0-9._:-] with '_' and truncates to 128 characters."""
    return _TRACE_ID_DISALLOWED.sub("_", raw)[:TRACE_ID_MAX_LENGTH]


def current_trace_id() -> str | None:
    """The sanitized id of the innermost active trace_scope, or None outside any scope."""
    return _current_trace_id.get()


@contextmanager
def trace_scope(trace_id: str) -> Iterator[str | None]:
    """Binds a sanitized trace id for the duration of the block (nestable, restored on exit).

    ContextVars are copied into asyncio tasks created inside the scope and into asyncio.to_thread,
    so model calls made there carry the id. An empty id opens a scope with no id.
    """
    cleaned = sanitize_trace_id(trace_id) if isinstance(trace_id, str) else ""
    token = _current_trace_id.set(cleaned or None)
    try:
        yield cleaned or None
    finally:
        _current_trace_id.reset(token)
