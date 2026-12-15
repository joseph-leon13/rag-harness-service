"""The telemetry guards in isolation: the span helper, metric labels, trace joining, log ids and
the environment refusal. The exporter-level end-to-end proof is in
tests/api/test_api_no_content_in_telemetry.py."""

import ast
import logging
from pathlib import Path

import pytest
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Link, SpanContext, Status, StatusCode, TraceFlags

from rag_harness_service.core import telemetry as telemetry_module
from rag_harness_service.core.exceptions import ConfigurationError
from rag_harness_service.core.observability import (
    REDACTED_KEY,
    REDACTED_VALUE,
    configure_logging,
    new_trace_id,
    telemetry_span,
)
from rag_harness_service.core.telemetry import (
    OTHER,
    SCRUBBED_SPAN_NAME,
    activate,
    build_telemetry,
    count_gateway_error,
    metric_attributes,
    scrub_span,
)
from rag_harness_service.core.telemetry import (
    REDACTED_KEY as TELEMETRY_REDACTED_KEY,
)
from rag_harness_service.core.tracing_guard import (
    content_capture_variables,
    refuse_content_capture,
)

SRC = Path(__file__).resolve().parents[2] / "src" / "rag_harness_service"
FREE_TEXT = "how long does the retention policy keep invoices"


@pytest.fixture
def exported():
    spans = InMemorySpanExporter()
    metrics = InMemoryMetricReader()
    previous = telemetry_module.active()
    activate(
        build_telemetry(
            service_name="test", otlp_endpoint=None, span_exporter=spans, metric_reader=metrics
        )
    )
    yield spans, metrics
    if previous is not None:
        activate(previous)


def test_the_span_helper_redacts_free_text_and_unknown_keys(exported):
    spans, _ = exported
    with telemetry_span("t", tenant_id="tenant-a", alias=FREE_TEXT, question="x") as span:
        span["chunks"] = 3
        span["answer"] = "y"
    (finished,) = spans.get_finished_spans()
    attributes = dict(finished.attributes)
    assert attributes["tenant_id"] == "tenant-a"
    assert attributes["chunks"] == 3
    assert attributes["alias"] == REDACTED_VALUE  # an allowed key with a free-text value
    assert "question" not in attributes and "answer" not in attributes
    assert attributes[REDACTED_KEY] == REDACTED_VALUE


def test_an_error_records_only_the_exception_class(exported):
    spans, _ = exported
    with pytest.raises(ValueError), telemetry_span("t", alias="fast"):
        raise ValueError(FREE_TEXT)
    (finished,) = spans.get_finished_spans()
    assert finished.status.status_code is StatusCode.ERROR
    assert not finished.status.description
    assert finished.events == ()  # no exception event: its message could quote a document
    assert dict(finished.attributes) == {"alias": "fast", "error.type": "ValueError"}


def test_the_helper_itself_records_no_exception_text():
    """The inner layer, before the exporter scrubber: no exception event, no status message."""
    from tests.api.test_api_no_content_in_telemetry import raw_spans

    telemetry = build_telemetry(service_name="test", otlp_endpoint=None)
    collector = raw_spans(telemetry)
    previous = telemetry_module.active()
    activate(telemetry)
    try:
        with pytest.raises(ValueError), telemetry_span("t"):
            raise ValueError(FREE_TEXT)
    finally:
        if previous is not None:
            activate(previous)
    (recorded,) = collector.spans
    assert recorded.events == ()
    assert not recorded.status.description


def test_a_span_joins_the_trace_it_is_given_and_links_the_active_one(exported):
    spans, _ = exported
    turn_trace = "0af7651916cd43dd8448eb211c80319c"
    with telemetry_span("request"):
        with telemetry_span("resumed", trace_id=turn_trace):
            pass
        active = otel_trace.get_current_span().get_span_context().trace_id
        with telemetry_span("same", trace_id=format(active, "032x")):
            pass
    by_name = {span.name: span for span in spans.get_finished_spans()}
    assert format(by_name["resumed"].context.trace_id, "032x") == turn_trace
    assert [link.context.trace_id for link in by_name["resumed"].links] == [
        by_name["request"].context.trace_id
    ]
    # a span given the active trace id is a plain child, with no link
    assert by_name["same"].context.trace_id == by_name["request"].context.trace_id
    assert by_name["same"].parent.span_id == by_name["request"].context.span_id
    assert by_name["same"].links == ()


@pytest.mark.parametrize("bad", [None, "not-hex", "0" * 31, "A" * 32])
def test_a_missing_or_malformed_trace_id_uses_the_active_context(exported, bad):
    spans, _ = exported
    with telemetry_span("outer"), telemetry_span("inner", trace_id=bad):
        pass
    by_name = {span.name: span for span in spans.get_finished_spans()}
    assert by_name["inner"].parent.span_id == by_name["outer"].context.span_id


def test_a_new_turn_id_is_random_even_inside_a_span(exported):
    """Never the active (possibly client-chosen) trace id; never shared by two turns."""
    with telemetry_span("request"):
        active = format(otel_trace.get_current_span().get_span_context().trace_id, "032x")
        first, second = new_trace_id(), new_trace_id()
    assert active not in (first, second) and first != second
    assert len(first) == 32 and int(first, 16) != 0


def test_metric_labels_are_clamped_to_their_enums():
    assert metric_attributes(kind="timeout", what="model call") == {
        "kind": "timeout",
        "what": "model call",
    }
    assert metric_attributes(kind=FREE_TEXT, outcome="ok", question="x") == {
        "kind": OTHER,
        "outcome": "ok",
    }


def test_a_counter_records_the_clamped_label(exported):
    _, metrics = exported
    count_gateway_error(FREE_TEXT, "model call")
    points = [
        dict(point.attributes)
        for resource in metrics.get_metrics_data().resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
        if metric.name == "rag.gateway.errors"
        for point in metric.data.data_points
    ]
    assert points == [{"kind": OTHER, "what": "model call"}]


def test_log_records_carry_the_active_trace_and_span_ids(exported, caplog):
    configure_logging("INFO")
    caplog.set_level(logging.INFO, logger="rag_harness_service")
    with telemetry_span("t"):
        logging.getLogger("rag_harness_service.test").info("inside")
    logging.getLogger("rag_harness_service.test").info("outside")
    (finished,) = exported[0].get_finished_spans()
    inside, outside = (r for r in caplog.records if r.name == "rag_harness_service.test")
    assert inside.otel_trace_id == format(finished.context.trace_id, "032x")
    assert inside.otel_span_id == format(finished.context.span_id, "016x")
    assert (outside.otel_trace_id, outside.otel_span_id) == ("-", "-")


@pytest.mark.parametrize(
    "environ",
    [
        {"OTEL_INSTRUMENTATION_HTTP_CAPTURE_HEADERS_CLIENT_REQUEST": ".*"},
        {"OTEL_INSTRUMENTATION_HTTP_CAPTURE_HEADERS_SERVER_RESPONSE": "authorization"},
        {"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "SPAN_ONLY"},
    ],
)
def test_content_capture_variables_refuse_startup_naming_only_the_variable(environ):
    with pytest.raises(ConfigurationError) as refused:
        refuse_content_capture(environ)
    ((name, value),) = environ.items()
    assert name in str(refused.value) and value not in str(refused.value)


def test_empty_or_unrelated_variables_are_not_refused():
    environ = {
        "OTEL_INSTRUMENTATION_HTTP_CAPTURE_HEADERS_CLIENT_REQUEST": " ",
        "OTEL_SERVICE_NAME": "x",
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "",
    }
    assert content_capture_variables(environ) == []
    refuse_content_capture(environ)


SPAN_CALLS = frozenset(
    {
        "start_as_current_span",
        "start_span",
        "set_attribute",
        "set_attributes",
        "add_event",
        "record_exception",
        "set_status",
        "update_name",
    }
)


def test_only_the_span_helper_creates_spans_or_sets_their_attributes():
    """The import allowlist confines the trace API to core/observability.py; this also catches a
    span object handed out and used elsewhere."""
    offenders = []
    for path in sorted(SRC.rglob("*.py")):
        relative = path.relative_to(SRC).as_posix()
        if relative == "core/observability.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in SPAN_CALLS
            ):
                offenders.append(f"{relative}:{node.lineno} {node.func.attr}")
    assert offenders == []


def test_the_startup_path_refuses_content_capture(monkeypatch):
    from rag_harness_service.core.tracing_guard import enforce_tracing_off

    monkeypatch.setenv("OTEL_INSTRUMENTATION_HTTP_CAPTURE_HEADERS_CLIENT_REQUEST", ".*")
    with pytest.raises(ConfigurationError, match="content capture"):
        enforce_tracing_off()


def _span(**overrides):
    context = SpanContext(trace_id=1, span_id=2, is_remote=False, trace_flags=TraceFlags(1))
    fields = {
        "name": "POST /api/v1/rag/documents/{doc_id}",
        "context": context,
        "attributes": {
            "http.route": "/api/v1/rag/documents/{doc_id}",
            "http.response.status_code": 500,
            "url.path": f"/api/v1/rag/documents/{FREE_TEXT}",
            "url.query": f"note={FREE_TEXT}",
            "url.full": "http://gateway:4000/v1/chat/completions",
            "db.statement.parameters": f"('{FREE_TEXT}',)",
            "exception.message": FREE_TEXT,
            "alias": FREE_TEXT,
            "tenant_id": "tenant-a",
            TELEMETRY_REDACTED_KEY: "<redacted>",
        },
        "events": (),
        "links": (Link(context, {"note": FREE_TEXT}),),
        "status": Status(StatusCode.ERROR, FREE_TEXT),
    }
    fields.update(overrides)
    return ReadableSpan(**fields)


def test_the_exporter_scrubber_keeps_only_structural_and_service_attributes():
    from opentelemetry.sdk.trace import Event

    scrubbed = scrub_span(_span(events=(Event("exception", {"exception.message": FREE_TEXT}),)))
    assert dict(scrubbed.attributes) == {
        "http.route": "/api/v1/rag/documents/{doc_id}",
        "http.response.status_code": 500,
        "tenant_id": "tenant-a",
        TELEMETRY_REDACTED_KEY: "<redacted>",
    }
    assert scrubbed.events == ()
    assert scrubbed.status.status_code is StatusCode.ERROR and not scrubbed.status.description
    assert [dict(link.attributes or {}) for link in scrubbed.links] == [{}]
    assert scrubbed.name == "POST /api/v1/rag/documents/{doc_id}"
    assert scrubbed.context == _span().context


def test_a_span_name_with_free_text_is_replaced():
    assert scrub_span(_span(name=f"GET {FREE_TEXT}?x")).name == SCRUBBED_SPAN_NAME


def test_the_metric_view_drops_unlisted_label_keys(exported):
    _, metrics = exported
    from rag_harness_service.core.telemetry import active

    counter = active().meter_provider.get_meter("probe").create_counter("probe.count")
    counter.add(1, {"kind": "timeout", "url.full": FREE_TEXT, "question": FREE_TEXT})
    points = [
        dict(point.attributes)
        for resource in metrics.get_metrics_data().resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
        if metric.name == "probe.count"
        for point in metric.data.data_points
    ]
    assert points == [{"kind": "timeout"}]
