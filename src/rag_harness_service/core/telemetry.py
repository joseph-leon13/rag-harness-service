"""OpenTelemetry providers and the service's metrics, built from Settings only.

One `Telemetry` per container: a tracer provider (always, so every turn has a real trace id) and a
meter provider. Export happens only when `TELEMETRY_OTLP_ENDPOINT` is set (OTLP over HTTP), or
when a test passes its own in-memory exporter. The endpoint, the service name and every recording
option are passed explicitly from Settings, and the providers are never installed as the
process-wide global, so FastAPI, psycopg and the model clients receive them by argument.

Content rule: spans, metrics and logs carry ids, durations, counts and status only. Two layers:

1. The service's own spans get their attributes through `core.observability` (the one span
   helper), and its metric labels are clamped to fixed enums here.
2. EVERY exported span, whoever created it (FastAPI, psycopg, httpx2, the service), passes
   `ScrubbingSpanExporter`: only allow-listed attribute keys survive, events (exception messages
   and stack traces) are dropped, status descriptions are blanked, link attributes are dropped and
   span names are clamped. Every metric passes a View that keeps only allow-listed label keys.
   This is the chokepoint; the helper is defence in depth.

Exporting log records is deliberately not wired: logs stay on stdout, with the trace and span id on
every line. The OTLP exporter itself still honours `OTEL_EXPORTER_OTLP_HEADERS` (collector auth);
no other `OTEL_*` variable changes what is recorded.
"""

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.metrics import Counter, Histogram, Meter, NoOpMeterProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import MetricReader, PeriodicExportingMetricReader
from opentelemetry.sdk.metrics.view import View
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Link, Status

logger = logging.getLogger(__name__)

INSTRUMENTATION_NAME: Final = "rag_harness_service"
EXPORT_TIMEOUT_SECONDS: Final = 5
METRIC_EXPORT_INTERVAL_MS: Final = 15_000

# Every metric attribute value is one of these. Anything else is recorded as "other", so a
# metric label can never carry text.
METRIC_ATTRIBUTE_VALUES: Final[Mapping[str, frozenset[str]]] = {
    "outcome": frozenset(
        {"completed", "failed", "left_for_recovery", "cancelled", "ok", "error", "insufficient"}
    ),
    "kind": frozenset(
        {
            "unreachable",
            "timeout",
            "rejected",
            "throttled",
            "server",
            "malformed",
            "unknown",
            "circuit_open",
            "database",
        }
    ),
    "what": frozenset({"embedding call", "model call"}),
}
OTHER: Final = "other"

# The attribute keys the service's own spans may carry (see core.observability), with id-like
# values only (ASCII letters, digits and `._:-`, at most 128 characters) or plain scalars.
SERVICE_SPAN_KEYS: Final = frozenset(
    {
        # the turn
        "tenant_id",
        "thread_id",
        "origin",
        "outcome",
        "streaming",
        # retrieval, redaction, the model call and the citation check: counts and the alias
        "top_k",
        "chunks",
        "stale_chunks",
        "redactions",
        "alias",
        "cited",
        "unknown_citations",
        "verified",
        # ingest
        "job_id",
    }
)
REDACTED_KEY: Final = "<redacted-key>"
REDACTED_VALUE: Final = "<redacted>"
SPAN_VALUE_PATTERN: Final = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")

# Structural attributes from the HTTP and database instrumentation: methods, status codes, the
# route TEMPLATE (never the raw path or query), the peer, the database system and the SQL text
# with its placeholders (bound values are never captured). Anything else is dropped at export:
# url.full, url.path, url.query, headers, db.statement.parameters, exception.* ...
STRUCTURAL_SPAN_KEYS: Final = frozenset(
    {
        "http.request.method",
        "http.request.method_original",
        "http.response.status_code",
        "http.route",
        "url.scheme",
        "server.address",
        "server.port",
        "network.protocol.name",
        "network.protocol.version",
        "error.type",
        "db.system",
        "db.system.name",
        "db.name",
        "db.namespace",
        "db.operation.name",
        "db.statement",
        "db.query.text",
        # older semantic-convention names the same instrumentations may emit
        "http.method",
        "http.status_code",
        "http.scheme",
        "http.flavor",
        "net.peer.name",
        "net.peer.port",
    }
)
STRUCTURAL_VALUE_MAX: Final = 8192
# Structural keys whose value can come from the client (the Host header, a raw method) or from an
# exception class: id-like values only, like the service's own keys.
ID_LIKE_STRUCTURAL_KEYS: Final = frozenset(
    {"server.address", "net.peer.name", "http.request.method_original", "error.type"}
)
SPAN_NAME_PATTERN: Final = re.compile(r"^[A-Za-z0-9 ._:/{}-]{1,128}$")
SCRUBBED_SPAN_NAME: Final = "span"

# Metric label keys that may be exported, for every instrument (the service's and the libraries').
METRIC_LABEL_KEYS: Final = frozenset(
    {"outcome", "kind", "what"} | (STRUCTURAL_SPAN_KEYS - {"db.statement", "db.query.text"})
)


def _keep_span_attribute(key: str, value: Any) -> bool:
    if key == REDACTED_KEY:
        return value == REDACTED_VALUE
    if key in SERVICE_SPAN_KEYS:
        if value == REDACTED_VALUE or isinstance(value, (bool, int, float)):
            return True
        return isinstance(value, str) and SPAN_VALUE_PATTERN.fullmatch(value) is not None
    if key in STRUCTURAL_SPAN_KEYS:
        if isinstance(value, (bool, int, float)):
            return True
        if not isinstance(value, str):
            return False
        if key in ID_LIKE_STRUCTURAL_KEYS:
            return SPAN_VALUE_PATTERN.fullmatch(value) is not None
        return len(value) <= STRUCTURAL_VALUE_MAX
    return False


def scrub_span(span: ReadableSpan) -> ReadableSpan:
    """The exported form of any span: allow-listed attributes only, no events, no status
    description, links without attributes, and a clamped name."""
    attributes = {
        key: value
        for key, value in (span.attributes or {}).items()
        if _keep_span_attribute(key, value)
    }
    name = span.name if SPAN_NAME_PATTERN.fullmatch(span.name or "") else SCRUBBED_SPAN_NAME
    return ReadableSpan(
        name=name,
        context=span.context,
        parent=span.parent,
        resource=span.resource,
        attributes=attributes,
        events=(),
        links=tuple(Link(link.context) for link in span.links),
        kind=span.kind,
        status=Status(span.status.status_code),
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=span.instrumentation_scope,
    )


class ScrubbingSpanExporter(SpanExporter):
    """Wraps every span exporter: the one place all exported spans pass."""

    def __init__(self, inner: SpanExporter) -> None:
        self._inner = inner

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return self._inner.export([scrub_span(span) for span in spans])

    def shutdown(self) -> None:
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return self._inner.force_flush(timeout_millis)


def metric_attributes(**attributes: str) -> dict[str, str]:
    """Clamp metric attributes to the fixed enums above; an unknown key is dropped."""
    clean: dict[str, str] = {}
    for key, value in attributes.items():
        allowed = METRIC_ATTRIBUTE_VALUES.get(key)
        if allowed is None:
            continue
        clean[key] = value if value in allowed else OTHER
    return clean


@dataclass(slots=True)
class Instruments:
    ingest_jobs: Counter
    ingest_retries: Counter
    gateway_errors: Counter
    retrieval_duration: Histogram

    @classmethod
    def from_meter(cls, meter: Meter) -> "Instruments":
        return cls(
            ingest_jobs=meter.create_counter(
                "rag.ingest.jobs", unit="{job}", description="Ingest jobs by final outcome"
            ),
            ingest_retries=meter.create_counter(
                "rag.ingest.retries", unit="{retry}", description="Ingest retries by failure kind"
            ),
            gateway_errors=meter.create_counter(
                "rag.gateway.errors", unit="{error}", description="Failed model calls by kind"
            ),
            retrieval_duration=meter.create_histogram(
                "rag.retrieval.duration", unit="ms", description="Retrieval time per question"
            ),
        )


@dataclass(slots=True)
class Telemetry:
    tracer_provider: TracerProvider
    meter_provider: MeterProvider
    instrument_libraries: bool  # psycopg and the model HTTP clients: only when something exports
    instruments: Instruments = field(init=False)

    def __post_init__(self) -> None:
        meter = self.meter_provider.get_meter(INSTRUMENTATION_NAME)
        self.instruments = Instruments.from_meter(meter)

    def shutdown(self) -> None:
        """Flush and stop both providers. Never raises: a collector that is down must not turn a
        clean shutdown into a crash."""
        for provider in (self.tracer_provider, self.meter_provider):
            try:
                provider.shutdown()
            except Exception as exc:
                logger.warning("telemetry shutdown failed (%s)", type(exc).__name__)


def build_telemetry(
    *,
    service_name: str,
    otlp_endpoint: str | None,
    span_exporter: SpanExporter | None = None,
    metric_reader: MetricReader | None = None,
) -> Telemetry:
    """`otlp_endpoint` is the collector's base URL (validated by Settings); the signal paths are
    appended here. `span_exporter` and `metric_reader` are test hooks (in-memory)."""
    # The plain constructor: no resource detectors, so no environment variable adds attributes.
    resource = Resource({"service.name": service_name})
    tracer_provider = TracerProvider(resource=resource)
    readers: list[MetricReader] = []
    if otlp_endpoint is not None:
        base = otlp_endpoint.rstrip("/")
        tracer_provider.add_span_processor(
            BatchSpanProcessor(
                ScrubbingSpanExporter(
                    OTLPSpanExporter(
                        endpoint=f"{base}/v1/traces", headers={}, timeout=EXPORT_TIMEOUT_SECONDS
                    )
                )
            )
        )
        readers.append(
            PeriodicExportingMetricReader(
                OTLPMetricExporter(
                    endpoint=f"{base}/v1/metrics", headers={}, timeout=EXPORT_TIMEOUT_SECONDS
                ),
                export_interval_millis=METRIC_EXPORT_INTERVAL_MS,
            )
        )
    if span_exporter is not None:
        tracer_provider.add_span_processor(
            SimpleSpanProcessor(ScrubbingSpanExporter(span_exporter))
        )
    if metric_reader is not None:
        readers.append(metric_reader)
    meter_provider = MeterProvider(
        resource=resource,
        metric_readers=readers,
        views=[View(instrument_name="*", attribute_keys=set(METRIC_LABEL_KEYS))],
    )
    exporting = otlp_endpoint is not None or span_exporter is not None or metric_reader is not None
    return Telemetry(
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        instrument_libraries=exporting,
    )


# The telemetry of the most recently built container. The span helper and the metric helpers
# read it; before any container exists they use no-op instruments.
_active: Telemetry | None = None
_noop_instruments: Final = Instruments.from_meter(NoOpMeterProvider().get_meter("noop"))


def activate(telemetry: Telemetry) -> None:
    global _active
    _active = telemetry


def deactivate(telemetry: Telemetry) -> None:
    """Called at shutdown: the helpers fall back to no-op unless another container took over."""
    global _active
    if _active is telemetry:
        _active = None


def active() -> Telemetry | None:
    return _active


def _instruments() -> Instruments:
    return _active.instruments if _active is not None else _noop_instruments


def count_ingest_job(outcome: str) -> None:
    _instruments().ingest_jobs.add(1, metric_attributes(outcome=outcome))


def count_ingest_retry(kind: str) -> None:
    _instruments().ingest_retries.add(1, metric_attributes(kind=kind))


def count_gateway_error(kind: str, what: str) -> None:
    _instruments().gateway_errors.add(1, metric_attributes(kind=kind, what=what))


def record_retrieval_duration(duration_ms: float, outcome: str) -> None:
    _instruments().retrieval_duration.record(duration_ms, metric_attributes(outcome=outcome))
