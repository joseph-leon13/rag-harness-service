"""No question, answer, document or prompt text may reach exported telemetry.

Exporter-level proof over the real app, the mock Gateway (through the real httpx2 client, so the
instrumented HTTP spans are included) and in-memory exporters. Three unique canaries ride a
document, a question and an answer through ingest, a query, a streamed query, and a model call
that fails with the canary in the upstream error body. Nothing exported may contain them: span
names, attributes, events, links, status descriptions, resources, and metric data-point
attributes. The expected spans and metrics must be present, so the check cannot pass vacuously,
and a control shows the scan does find a canary when one is exported.
"""

import pytest
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from rag_harness_service.core.telemetry import Telemetry, build_telemetry
from tests.api.test_api_no_content_in_logs import (
    ANSWER_CANARY,
    DOC,
    DOC_CANARY,
    QUERY,
    QUESTION,
    QUESTION_CANARY,
    STREAM,
    _chat_json_reply,
    _chat_stream_reply,
)
from tests.fakes import auth_header
from tests.gatewaymock import (
    DEFAULT_ALIASES,
    MockGateway,
    Reply,
    make_provider,
    skip_retry_backoff,
)

CANARIES = (DOC_CANARY, QUESTION_CANARY, ANSWER_CANARY)


@pytest.fixture(autouse=True)
def _no_retry_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    skip_retry_backoff(monkeypatch)


async def _build(make_rig, *, telemetry: Telemetry):
    gateway = MockGateway(dimensions=256, aliases=(*DEFAULT_ALIASES, "smart2"))
    rig = await make_rig(models=make_provider(gateway), telemetry=telemetry)
    return rig, gateway


def in_memory_telemetry() -> tuple[Telemetry, InMemorySpanExporter, InMemoryMetricReader]:
    spans = InMemorySpanExporter()
    metrics = InMemoryMetricReader()
    telemetry = build_telemetry(
        service_name="test", otlp_endpoint=None, span_exporter=spans, metric_reader=metrics
    )
    return telemetry, spans, metrics


class RawSpans(SpanProcessor):
    """Collects spans as recorded, before the exporter scrubber: tests the inner layers."""

    def __init__(self) -> None:
        self.spans: list[ReadableSpan] = []

    def on_end(self, span: ReadableSpan) -> None:
        self.spans.append(span)


def raw_spans(telemetry: Telemetry) -> RawSpans:
    collector = RawSpans()
    telemetry.tracer_provider.add_span_processor(collector)
    return collector


def exported_text(spans: InMemorySpanExporter, metrics: InMemoryMetricReader) -> str:
    """Everything an exporter would send, as one searchable string."""
    parts: list[str] = []
    for span in spans.get_finished_spans():
        parts.append(span.name)
        parts.append(repr(dict(span.attributes or {})))
        parts.append(repr(span.status.description))
        parts.append(repr(dict(span.resource.attributes)))
        for event in span.events:
            parts.append(event.name)
            parts.append(repr(dict(event.attributes or {})))
        for link in span.links:
            parts.append(repr(dict(link.attributes or {})))
    data = metrics.get_metrics_data()
    for resource_metrics in data.resource_metrics if data else ():
        parts.append(repr(dict(resource_metrics.resource.attributes)))
        for scope_metrics in resource_metrics.scope_metrics:
            for metric in scope_metrics.metrics:
                parts.append(metric.name)
                parts.append(metric.description or "")
                for point in metric.data.data_points:
                    parts.append(repr(dict(point.attributes or {})))
    return "\n".join(parts)


def metric_names(metrics: InMemoryMetricReader) -> set[str]:
    data = metrics.get_metrics_data()
    return {
        metric.name
        for resource_metrics in data.resource_metrics
        for scope_metrics in resource_metrics.scope_metrics
        for metric in scope_metrics.metrics
    }


async def test_no_content_reaches_any_exported_span_or_metric(make_rig):
    telemetry, spans, metrics = in_memory_telemetry()
    rig, gateway = await _build(make_rig, telemetry=telemetry)

    await rig.seed(DOC)
    gateway.script("/chat/completions", _chat_json_reply(ANSWER_CANARY))
    answered = await rig.client.post(QUERY, headers=auth_header(), json={"question": QUESTION})
    assert answered.status_code == 200
    gateway.script("/chat/completions", _chat_stream_reply(ANSWER_CANARY))
    streamed = await rig.client.post(STREAM, headers=auth_header(), json={"question": QUESTION})
    assert streamed.status_code == 200
    # A failing model call whose upstream error body quotes the canaries.
    gateway.script(
        "/chat/completions",
        Reply(400, json={"error": {"message": f"bad input {QUESTION_CANARY} {ANSWER_CANARY}"}}),
    )
    failed = await rig.client.post(QUERY, headers=auth_header(), json={"question": QUESTION})
    assert failed.status_code == 502

    names = {span.name for span in spans.get_finished_spans()}
    expected_spans = {
        "ingest.job",
        "rag.turn",
        "rag.redact",
        "rag.retrieve",
        "rag.model_call",
        "rag.citation_check",
    }
    assert expected_spans <= names, names
    assert any(name.startswith("POST /api/v1/rag/") for name in names), names  # FastAPI
    assert any(name == "POST" for name in names), names  # the model HTTP client (httpx2)
    assert {
        "rag.ingest.jobs",
        "rag.retrieval.duration",
        "rag.gateway.errors",
        "http.server.request.duration",
    } <= metric_names(metrics)

    text = exported_text(spans, metrics)
    for canary in CANARIES:
        assert canary not in text, canary


async def test_the_scan_finds_a_canary_that_is_exported():
    """Control: the scan does find a canary that survives export. The scrubber passes SQL text
    (placeholders only, by the instrumentation's settings), so a canary put there is exported;
    one in an unlisted attribute is not."""
    telemetry, spans, metrics = in_memory_telemetry()
    tracer = telemetry.tracer_provider.get_tracer("control")
    with tracer.start_as_current_span("control") as span:
        span.set_attribute("db.statement", f"SELECT {QUESTION_CANARY}")
        span.set_attribute("leak", ANSWER_CANARY)
    text = exported_text(spans, metrics)
    assert QUESTION_CANARY in text
    assert ANSWER_CANARY not in text


async def test_a_turn_trace_id_is_the_opentelemetry_trace_id_of_its_spans(make_rig):
    telemetry, spans, _ = in_memory_telemetry()
    rig, gateway = await _build(make_rig, telemetry=telemetry)
    await rig.seed(DOC)
    gateway.script("/chat/completions", _chat_json_reply("an answer"))
    response = await rig.client.post(QUERY, headers=auth_header(), json={"question": QUESTION})
    assert response.status_code == 200
    trace_id = response.json()["trace_id"]

    turn = [span for span in spans.get_finished_spans() if span.name == "rag.turn"]
    assert [format(span.context.trace_id, "032x") for span in turn] == [trace_id]
    # The request has its own trace; the turn links it.
    (request,) = [s for s in spans.get_finished_spans() if s.name == "POST /api/v1/rag/query"]
    assert format(request.context.trace_id, "032x") != trace_id
    assert [link.context.span_id for link in turn[0].links] == [request.context.span_id]
    # The Gateway received the same id, and a W3C traceparent in the same trace.
    chat_calls = gateway.requests_to("/chat/completions")
    assert chat_calls[-1].headers["x-litellm-trace-id"] == trace_id
    assert chat_calls[-1].headers["traceparent"].split("-")[1] == trace_id


async def test_health_checks_produce_no_spans(make_rig):
    telemetry, spans, _ = in_memory_telemetry()
    rig, _ = await _build(make_rig, telemetry=telemetry)
    spans.clear()
    for path in ("/api/v1/health", "/api/v1/ready"):
        assert (await rig.client.get(path)).status_code == 200
    assert spans.get_finished_spans() == ()


async def test_a_client_traceparent_never_becomes_a_turn_id(make_rig):
    telemetry, spans, _ = in_memory_telemetry()
    rig, gateway = await _build(make_rig, telemetry=telemetry)
    await rig.seed(DOC)
    client_trace = "4bf92f3577b34da6a3ce929d0e0e4736"
    headers = {**auth_header(), "traceparent": f"00-{client_trace}-00f067aa0ba902b7-01"}
    trace_ids = []
    for _ in range(2):
        gateway.script("/chat/completions", _chat_json_reply("an answer"))
        response = await rig.client.post(QUERY, headers=headers, json={"question": QUESTION})
        assert response.status_code == 200
        trace_ids.append(response.json()["trace_id"])
    assert client_trace not in trace_ids
    assert trace_ids[0] != trace_ids[1]


async def test_an_exception_quoting_content_in_a_model_http_call_is_not_exported(make_rig):
    """The httpx2 instrumentation records exceptions (message and stack trace) by default."""
    import httpx2

    telemetry, spans, metrics = in_memory_telemetry()
    rig, gateway = await _build(make_rig, telemetry=telemetry)
    await rig.seed(DOC)
    gateway.script(
        "/chat/completions", httpx2.ConnectError(f"refused {QUESTION_CANARY} {ANSWER_CANARY}")
    )
    response = await rig.client.post(QUERY, headers=auth_header(), json={"question": QUESTION})
    assert response.status_code == 502
    assert any(
        span.name == "POST" and span.status.status_code.name == "ERROR"
        for span in spans.get_finished_spans()
    ), "the failing model HTTP call was not traced"
    text = exported_text(spans, metrics)
    for canary in CANARIES:
        assert canary not in text, canary


async def test_a_raw_path_or_query_string_is_not_exported(make_rig):
    telemetry, spans, metrics = in_memory_telemetry()
    rig, _ = await _build(make_rig, telemetry=telemetry)
    path = f"/api/v1/rag/documents/merger%20plan%20{DOC_CANARY}?note={QUESTION_CANARY}"
    response = await rig.client.get(path, headers=auth_header())
    assert response.status_code in (404, 422)
    assert any(
        (span.attributes or {}).get("http.route") == "/api/v1/rag/documents/{doc_id}"
        for span in spans.get_finished_spans()
    ), "the request span was not exported"
    text = exported_text(spans, metrics)
    for canary in CANARIES:
        assert canary not in text, canary


async def test_a_host_header_with_free_text_is_not_exported(make_rig):
    """server.address comes from the client's Host header: only an id-like value is kept."""
    telemetry, spans, metrics = in_memory_telemetry()
    rig, _ = await _build(make_rig, telemetry=telemetry)
    canary = "canary-host-4e1d"  # lowercase: the hostname is lowercased before it is recorded
    host = f"merger plan {canary}"
    response = await rig.client.get(
        "/api/v1/rag/documents/some-doc", headers={**auth_header(), "host": host}
    )
    assert response.status_code in (400, 404)
    assert any(
        (span.attributes or {}).get("http.route") == "/api/v1/rag/documents/{doc_id}"
        for span in spans.get_finished_spans()
    ), "the request span was not exported"
    assert canary not in exported_text(spans, metrics)
