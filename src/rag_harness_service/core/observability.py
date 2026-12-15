"""Logging and span helpers: the ONE place a span is created or given attributes.

`telemetry_span` is an OpenTelemetry span; `log_span` is the same span plus a start/end log line.
Both sanitize their attributes first (`ALLOWED_SPAN_KEYS`, id-like values only), so no question,
answer, document or prompt text can reach a span. The import allowlist confines the OpenTelemetry
trace API to this module and `core.telemetry` (providers and metrics), so no other module can set
a span attribute directly.
"""

import hashlib
import logging
import re
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry import trace as otel_trace
from opentelemetry.trace import (
    Link,
    NonRecordingSpan,
    SpanContext,
    Status,
    StatusCode,
    TraceFlags,
)

from rag_harness_service.core import telemetry

LOGGER_NAME = "rag_harness_service"
_logger = logging.getLogger(f"{LOGGER_NAME}.span")
# HTTP libraries log "HTTP Request: POST <full url>" at INFO on every call: the Gateway URL (and,
# with a misconfigured URL, anything in it) would land in every log. WARNING keeps their real
# problems and drops the per-call line; the service logs its own `gateway_call` line.
# httpx2/httpcore2 are what the OpenAI SDK really runs on; their DEBUG lines carry response headers
# (including the Gateway's x-litellm-model-api-base) and connect host/port.
QUIET_HTTP_LOGGERS = ("httpx", "httpx2", "httpcore", "httpcore2")


LOG_FORMAT = (
    "%(asctime)s %(levelname)s %(name)s trace_id=%(otel_trace_id)s span_id=%(otel_span_id)s "
    "%(message)s"
)
_record_factory_installed = False


def _install_trace_ids_on_log_records() -> None:
    """Every log record carries `otel_trace_id` and `otel_span_id` (or "-") from the active span,
    so a log line can be matched to its trace. Installed once per process."""
    global _record_factory_installed
    if _record_factory_installed:
        return
    base_factory = logging.getLogRecordFactory()

    def factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
        record = base_factory(*args, **kwargs)
        span_context = otel_trace.get_current_span().get_span_context()
        if span_context.is_valid:
            record.otel_trace_id = format(span_context.trace_id, "032x")
            record.otel_span_id = format(span_context.span_id, "016x")
        else:
            record.otel_trace_id = "-"
            record.otel_span_id = "-"
        return record

    logging.setLogRecordFactory(factory)
    _record_factory_installed = True


def configure_logging(level: str = "INFO") -> None:
    numeric = logging.getLevelName(level.upper())
    if not isinstance(numeric, int):
        raise ValueError(f"unknown log level: {level!r}")
    _install_trace_ids_on_log_records()
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(format=LOG_FORMAT)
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
ALLOWED_SPAN_KEYS = telemetry.SERVICE_SPAN_KEYS
REDACTED_KEY = telemetry.REDACTED_KEY
REDACTED_VALUE = telemetry.REDACTED_VALUE
_SPAN_VALUE_ALLOWED = telemetry.SPAN_VALUE_PATTERN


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


_TRACE_ID_HEX = re.compile(r"^[0-9a-f]{32}$")


def _otel_attributes(span_attributes: dict[str, Any]) -> dict[str, Any]:
    """Sanitized attributes in the form OpenTelemetry accepts (it refuses None values)."""
    return {key: value for key, value in span_attributes.items() if value is not None}


def _parent(trace_id: str | None) -> tuple[otel_context.Context | None, list[Link]]:
    """The parent for a span that must belong to trace `trace_id`.

    None, or the active span is already in that trace: the active context. Otherwise (a resumed
    turn, or no active span) the span joins `trace_id` under a stable remote parent derived from
    it, and links the active span (the request that resumed it) when there is one."""
    if trace_id is None or not _TRACE_ID_HEX.fullmatch(trace_id):
        return None, []
    active = otel_trace.get_current_span().get_span_context()
    wanted = int(trace_id, 16)
    if active.is_valid and active.trace_id == wanted:
        return None, []
    parent_span_id = int.from_bytes(hashlib.sha256(trace_id.encode()).digest()[:8], "big") or 1
    parent = SpanContext(
        trace_id=wanted,
        span_id=parent_span_id,
        is_remote=True,
        trace_flags=TraceFlags(TraceFlags.SAMPLED),
    )
    links = [Link(active)] if active.is_valid else []
    return otel_trace.set_span_in_context(NonRecordingSpan(parent)), links


def _tracer() -> otel_trace.Tracer:
    active = telemetry.active()
    if active is None:
        return otel_trace.NoOpTracer()
    return active.tracer_provider.get_tracer(telemetry.INSTRUMENTATION_NAME)


@contextmanager
def telemetry_span(
    name: str, *, trace_id: str | None = None, **attributes: Any
) -> Iterator[dict[str, Any]]:
    """An OpenTelemetry span whose attributes are sanitized (see `_sanitize_span`); the caller
    may add keys to the yielded dict, which are sanitized again at the end. An exception marks
    the span as an error with only its class name (`error.type`): exception messages can quote a
    document or an upstream response, so they are never recorded. Always re-raises.

    `trace_id` (32 lowercase hex) puts the span in that trace even when the active span is in
    another one (a turn resumed by a later request)."""
    span_attributes: dict[str, Any] = dict(attributes)
    _sanitize_span(span_attributes)
    parent, links = _parent(trace_id)
    with _tracer().start_as_current_span(
        name,
        context=parent,
        links=links,
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        try:
            yield span_attributes
        except BaseException as exc:
            _sanitize_span(span_attributes)
            span.set_attributes(_otel_attributes(span_attributes))
            span.set_attribute("error.type", type(exc).__name__)
            span.set_status(Status(StatusCode.ERROR))
            raise
        _sanitize_span(span_attributes)
        span.set_attributes(_otel_attributes(span_attributes))


@contextmanager
def log_span(
    name: str, *, trace_id: str | None = None, **attributes: Any
) -> Iterator[dict[str, Any]]:
    """`telemetry_span` plus start/end log lines with duration_ms and the sanitized attributes;
    logs an error line with the exception type, ALWAYS re-raises."""
    with telemetry_span(name, trace_id=trace_id, **attributes) as span_attributes:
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
    """A new turn id: random and minted here, never taken from a request. It is the turn's
    `TraceRecord.trace_id`, its `x-litellm-trace-id`, and (32 lowercase hex) the OpenTelemetry trace
    id of its spans, which link the request that ran them. A client-supplied `traceparent` cannot
    choose it, and several turns in one request (an eval run) never share one."""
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
