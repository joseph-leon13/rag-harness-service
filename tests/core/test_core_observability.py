import logging

import pytest

from rag_harness_service.core.observability import configure_logging, log_span, new_trace_id


def test_start_and_end_logged_with_duration_and_added_attrs(caplog):
    caplog.set_level(logging.INFO)
    with log_span("retrieve", tenant="t") as attrs:
        attrs["hits"] = 3
    text = caplog.text
    assert "span_start name=retrieve" in text
    assert "span_end name=retrieve" in text
    assert "duration_ms=" in text and "'hits': 3" in text and "'tenant': 't'" in text


def test_error_logged_and_reraised(caplog):
    caplog.set_level(logging.INFO)
    with pytest.raises(KeyError):
        with log_span("boom"):
            raise KeyError("x")
    assert "span_error name=boom exc_type=KeyError" in caplog.text
    assert "span_end" not in caplog.text


def test_base_exception_reraised(caplog):
    caplog.set_level(logging.INFO)
    with pytest.raises(KeyboardInterrupt):
        with log_span("stop"):
            raise KeyboardInterrupt
    assert "span_error name=stop" in caplog.text


def test_trace_id_is_unique_hex():
    a, b = new_trace_id(), new_trace_id()
    assert a != b and len(a) == 32 and int(a, 16) >= 0


def test_configure_logging_rejects_unknown_level():
    with pytest.raises(ValueError):
        configure_logging("LOUD")


def test_configure_logging_sets_level():
    logger = logging.getLogger("rag_harness_service")
    root = logging.getLogger()
    before = (logger.level, root.level)
    try:
        configure_logging("warning")
        assert logger.level == logging.WARNING
    finally:
        logger.setLevel(before[0])
        root.setLevel(before[1])
