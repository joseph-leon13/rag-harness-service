import asyncio
import logging

import pytest

from rag_harness_service.core.observability import (
    configure_logging,
    current_trace_id,
    log_span,
    new_trace_id,
    sanitize_trace_id,
    trace_scope,
)


def test_start_and_end_logged_with_duration_and_added_attrs(caplog):
    caplog.set_level(logging.INFO)
    with log_span("retrieve", tenant_id="t", outcome="error") as attrs:
        attrs["outcome"] = "completed"
    text = caplog.text
    assert "span_start name=retrieve" in text
    assert "span_end name=retrieve" in text
    assert (
        "duration_ms=" in text and "'outcome': 'completed'" in text and "'tenant_id': 't'" in text
    )


def test_error_logged_and_reraised(caplog):
    caplog.set_level(logging.INFO)
    with pytest.raises(KeyError):
        with log_span("boom"):
            raise KeyError("x")
    assert "span_error name=boom exc_type=KeyError" in caplog.text
    assert "span_end" not in caplog.text


def test_allowed_ids_pass_through_unchanged(caplog):
    caplog.set_level(logging.INFO)
    with log_span(
        "turn", tenant_id="tenant-a", thread_id="thr-1.2_3:4", origin="api", outcome="error"
    ) as span:
        assert span["outcome"] == "error"
    assert "tenant-a" in caplog.text and "thr-1.2_3:4" in caplog.text
    assert "<redacted>" not in caplog.text


def test_question_like_string_with_spaces_is_redacted(caplog):
    caplog.set_level(logging.INFO)
    with log_span("turn", tenant_id="how long does the retention policy keep") as span:
        assert span["tenant_id"] == "<redacted>"
    assert "how long does the retention policy keep" not in caplog.text
    assert "<redacted>" in caplog.text


def test_long_string_is_redacted(caplog):
    caplog.set_level(logging.INFO)
    with log_span("turn", thread_id="a" * 200) as span:
        assert span["thread_id"] == "<redacted>"
    assert "<redacted>" in caplog.text and "a" * 200 not in caplog.text


def test_dict_list_bytes_values_are_redacted(caplog):
    caplog.set_level(logging.INFO)
    with log_span(
        "turn",
        tenant_id=["a", "b"],
        thread_id={"x": "y"},
        origin=b"raw",
        outcome=3.14,
    ) as span:
        assert span["outcome"] == 3.14 and span["origin"] == "<redacted>"
    text = caplog.text
    assert "'a'" not in text and "['a', 'b']" not in text


def test_unknown_key_is_renamed_and_value_redacted(caplog):
    caplog.set_level(logging.INFO)
    with log_span("turn", tenant_id="tenant-a", question="secret text here") as span:
        assert "question" not in span and "<redacted-key>" in span
        assert span["<redacted-key>"] == "<redacted>"
    assert "secret text here" not in caplog.text
    assert "<redacted-key>" in caplog.text


def test_key_added_after_start_is_checked_at_span_end(caplog):
    caplog.set_level(logging.INFO)
    with log_span("turn", tenant_id="tenant-a") as span:
        span["question"] = "leaked answer text"
    text = caplog.text
    assert "leaked answer text" not in text
    assert "span_end" in text and "<redacted>" in text


def test_warning_names_the_key_but_never_the_value(caplog):
    caplog.set_level(logging.WARNING)
    with log_span("turn", tenant_id="unique secret value here"):
        pass
    for record in caplog.records:
        if "span attribute rejected" in record.getMessage():
            assert "tenant_id" in record.getMessage()
            assert "unique secret value here" not in record.getMessage()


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


@pytest.mark.parametrize("level", ["DEBUG", "INFO", "WARNING", "ERROR"])
def test_configure_logging_silences_the_http_libraries_per_call_url_lines(level):
    # httpx/httpx2 log "HTTP Request: POST <url>" at INFO: that would put the Gateway URL in every
    # log. At DEBUG the service still logs its own lines.
    names = ("httpx", "httpx2", "httpcore", "rag_harness_service")
    before = {name: logging.getLogger(name).level for name in names}
    root_before = logging.getLogger().level
    try:
        configure_logging(level)
        for name in ("httpx", "httpx2", "httpcore"):
            assert logging.getLogger(name).getEffectiveLevel() >= logging.WARNING
        assert logging.getLogger("rag_harness_service").level == getattr(logging, level)
    finally:
        for name, old in before.items():
            logging.getLogger(name).setLevel(old)
        logging.getLogger().setLevel(root_before)


def test_no_trace_id_outside_a_scope():
    assert current_trace_id() is None


def test_scope_binds_and_restores_including_nesting_and_errors():
    with trace_scope("outer") as outer:
        assert outer == "outer" and current_trace_id() == "outer"
        with trace_scope("inner"):
            assert current_trace_id() == "inner"
        assert current_trace_id() == "outer"
        with pytest.raises(RuntimeError):
            with trace_scope("failing"):
                raise RuntimeError("x")
        assert current_trace_id() == "outer"
    assert current_trace_id() is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("abc-1.2_3:4", "abc-1.2_3:4"),
        ("a b", "a_b"),
        ("x\r\nHeader: 1", "x__Header:_1"),
        ("é/\x00;", "____"),
        ("a" * 200, "a" * 128),
    ],
)
def test_ids_are_sanitized_to_header_safe_charset(raw, expected):
    assert sanitize_trace_id(raw) == expected
    with trace_scope(raw):
        assert current_trace_id() == expected


@pytest.mark.parametrize("raw", ["", None, 5])
def test_empty_or_non_string_id_opens_a_scope_with_no_id(raw):
    with trace_scope("outer"):
        with trace_scope(raw) as bound:
            assert bound is None and current_trace_id() is None
        assert current_trace_id() == "outer"


async def test_id_survives_to_thread_and_created_tasks_and_is_isolated_between_tasks():
    async def read_later():
        await asyncio.sleep(0)
        return current_trace_id()

    with trace_scope("job-1"):
        task = asyncio.create_task(read_later())
        threaded = await asyncio.to_thread(current_trace_id)
    assert threaded == "job-1"
    assert await task == "job-1"

    async def scoped(name):
        with trace_scope(name):
            await asyncio.sleep(0.01)
            return current_trace_id()

    assert await asyncio.gather(scoped("a"), scoped("b")) == ["a", "b"]
    assert current_trace_id() is None
