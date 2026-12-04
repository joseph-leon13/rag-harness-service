"""Logging and span helpers."""

import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

LOGGER_NAME = "rag_harness_service"
_logger = logging.getLogger(f"{LOGGER_NAME}.span")


def configure_logging(level: str = "INFO") -> None:
    numeric = logging.getLevelName(level.upper())
    if not isinstance(numeric, int):
        raise ValueError(f"unknown log level: {level!r}")
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger(LOGGER_NAME).setLevel(numeric)
    root.setLevel(numeric)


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
