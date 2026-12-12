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


# Spans and logs carry ids, durations, counts and status, NEVER question, answer, document or
# prompt text. The exact attribute names a span may carry, minimal and explicit: every key the
# current callers pass. A value may only be a bool/int/float/None or a short id/enum-like string
# (ASCII letters, digits and `._:-`, at most TRACE_ID_MAX_LENGTH chars).
ALLOWED_SPAN_KEYS = frozenset({"tenant_id", "thread_id", "origin", "outcome", "streaming"})
REDACTED_KEY = "<redacted-key>"
REDACTED_VALUE = "<redacted>"
_SPAN_VALUE_ALLOWED = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


def _value_allowed(value: Any) -> bool:
    """Whether a span attribute value fits the id/enum charset pattern (or is a plain scalar)."""
    if value is None or isinstance(value, bool) or isinstance(value, (int, float)):
        return True
    return isinstance(value, str) and _SPAN_VALUE_ALLOWED.fullmatch(value) is not None


def _sanitize_span(span_attributes: dict[str, Any]) -> None:
    """Enforce the no-content rule in place: rejects unknown keys and non-id/enum values, emitting
    one warning per offending span that names only the key, never the value. Never raises. The
    pass is idempotent so a second run (span end/error) does not re-flag sentinels it wrote."""
    rejected: list[str] = []
    for key in list(span_attributes):
        value = span_attributes[key]
        if key == REDACTED_KEY or value == REDACTED_VALUE:
            continue  # already redacted by an earlier pass
        if key not in ALLOWED_SPAN_KEYS:
            rejected.append(key)
            span_attributes.pop(key)
            span_attributes[REDACTED_KEY] = REDACTED_VALUE
        elif not _value_allowed(value):
            rejected.append(key)
            span_attributes[key] = REDACTED_VALUE
    if rejected:
        _logger.warning("span attribute rejected: %s", ", ".join(sorted(rejected)))


@contextmanager
def log_span(name: str, **attributes: Any) -> Iterator[dict[str, Any]]:
    """Logs start/end with duration_ms + attributes (caller may add keys to the yielded dict),
    logs error with exc type, ALWAYS re-raises. Attributes are sanitized so no question/answer/
    document/prompt text can reach a span or log."""
    span_attributes: dict[str, Any] = dict(attributes)
    _sanitize_span(span_attributes)
    started = time.perf_counter()
    _logger.info("span_start name=%s attributes=%s", name, span_attributes)
    try:
        yield span_attributes
    except BaseException as exc:
        duration_ms = (time.perf_counter() - started) * 1000
        _sanitize_span(span_attributes)
        _logger.error(
            "span_error name=%s exc_type=%s duration_ms=%.2f attributes=%s",
            name,
            type(exc).__name__,
            duration_ms,
            span_attributes,
        )
        raise
    duration_ms = (time.perf_counter() - started) * 1000
    _sanitize_span(span_attributes)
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
