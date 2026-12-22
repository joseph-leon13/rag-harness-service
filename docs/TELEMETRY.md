# Telemetry

What is exported, and how content is kept out of it.

The service emits OpenTelemetry traces and metrics, exported over OTLP/HTTP to
`TELEMETRY_OTLP_ENDPOINT` when it is set (nothing is exported otherwise). In Compose, the app and
the Gateway both send to `otel-collector`. The collector forwards traces to Jaeger
(`http://127.0.0.1:56686`) and metrics to Prometheus (`http://127.0.0.1:59090`).

- **Network.** The app and the Gateway can reach only the collector, and only the collector can
  reach Jaeger and Prometheus, so nothing gets to the viewers without passing its filters. Both of
  those networks are internal, with no route out. Jaeger and Prometheus also share a third network
  that exists only to publish their UIs on loopback. That one is not internal, so they could reach
  the internet; neither is configured to.
- **Storage.** Traces and metrics are kept in memory (on a tmpfs for Prometheus) and are lost on
  restart.
- **Connected traces.** The Gateway's spans join the app's traces: model calls carry a W3C
  `traceparent`.

The app's endpoint, service name and recording options come from Settings. Its OTLP exporter still
honours `OTEL_EXPORTER_OTLP_HEADERS` (collector authentication); no other `OTEL_*` variable changes
what it records, and the ones that would copy content are refused (below).

- **Traces.** One server span per request (FastAPI's built-in support; health checks excluded), a
  span per database statement (psycopg) and per model HTTP call (the SDK's httpx2 clients), plus
  `rag.turn`, `rag.redact`, `rag.retrieve`, `rag.model_call`, `rag.citation_check`,
  `rag.retrieve_only` and `ingest.job`. Model calls send a W3C `traceparent`, so the Gateway's
  spans can join the trace.
- **Trace id.** Each turn gets a random id minted by the service: the `trace_id` a query returns,
  its `TraceRecord`, the `x-litellm-trace-id` sent to the Gateway, and the OpenTelemetry trace id of
  the turn's spans, which link the request that ran them. A `traceparent` sent by a client never
  becomes a turn id, and a turn resumed by a later request rejoins its own trace. An ingest job
  keeps its job id as `x-litellm-trace-id`. In a trace viewer, a turn's trace starts under a
  parent span that is never exported (it is what lets a resumed turn rejoin the same trace), and
  the request trace is reached through the turn's link; the question's redaction span stays in the
  request trace, because it runs before the turn id exists.
- **Metrics.** `http.server.request.duration`, `rag.retrieval.duration`, `rag.ingest.jobs` (by
  outcome), `rag.ingest.retries` (by failure kind), `rag.gateway.errors` (by kind), and the model
  client's request duration. The service's labels are fixed enums (anything else is recorded as
  `other`), and every instrument keeps only allow-listed label keys.
- **Logs** stay on stdout and are not exported. Each line carries `trace_id=` and `span_id=`.

**No content.** Spans and metrics carry ids, durations, counts and status only, never question,
answer, document or tenant text.

- **Every exported span passes one scrubber** (`core/telemetry.py`), whoever created it:
  - Only allow-listed attributes survive: the service's ids and counts, and structural HTTP and
    database fields. The route template is kept, never the raw URL path or query.
  - Events are dropped, so exception messages and stack traces never leave.
  - Status messages are blanked, link attributes are dropped, and span names are clamped.
- **The service's own spans** also get their attributes from one sanitizing helper
  (`core/observability.py`). The import allowlist confines the OpenTelemetry trace API to that
  module and the scrubber's, and a test fails if span attributes are set anywhere else.
- **Database spans** carry SQL with placeholders and never a bound value; parameter capture is off.
- **Startup refuses** `OTEL_INSTRUMENTATION_HTTP_CAPTURE_HEADERS_*` and
  `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT`, which would copy headers (the Gateway key)
  or prompts into spans.
- **Exporter-level tests** send marker text through:
  - ingest, a query, a streamed query, a model call failing with a 400, and a model HTTP call
    raising an exception that quotes the markers;
  - a raw URL path and query string;
  - on Postgres, the same writes plus a database error that quotes a value.

  They fail if any exported span name, attribute, event, status, link, resource or metric label
  contains the marker text.

**The collector is the second line, and the Gateway's only one.** The Gateway's `otel` callback
records prompts and responses by default. It runs with `turn_off_message_logging: true` and
`OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=NO_CONTENT`, but its error spans still carry
error text and tracebacks as attributes. So the collector (`docker/otel/collector.yaml`):

- drops every span event;
- blanks every status message;
- keeps only allow-listed attribute keys on spans, metric data points and resources. These are the
  app's keys, structural HTTP and database fields, and the Gateway's model and token-count fields;
  never URLs, messages or error text.

**Jaeger** would otherwise trace its own UI requests (raw paths, client addresses) straight into
its storage; it runs with `OTEL_TRACES_SAMPLER=always_off`, which stops that (its config file's
tracing level does not). It also runs without its MCP, sampling and Zipkin endpoints.
**Prometheus** scrapes nothing; it only receives from the collector.

Tests pin the collector's pipelines and allow-list, the Jaeger extensions and the Gateway switches.
The allow-list is also checked against the app's own keys, so the two cannot drift apart.

A live check runs against the running stack with `pytest -m observability`
(`tests/gateway/test_gateway_observability_live.py`; needs the `dev` profile up). It sends a
unique marker through the Gateway, then searches Jaeger and Prometheus for it. It also checks that
Jaeger holds no spans of its own and that every exported attribute is on the collector's list.
