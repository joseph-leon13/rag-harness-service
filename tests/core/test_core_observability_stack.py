"""The observability stack in Compose: what the collector lets through, what the viewers expose,
and the Gateway's telemetry switches. Static checks of the committed files; the live check (marker
text through the running stack, then searched for in Jaeger and Prometheus) is
described in docs/TELEMETRY.md."""

from pathlib import Path

import yaml

from rag_harness_service.core import telemetry

ROOT = Path(__file__).resolve().parents[2]
COLLECTOR = yaml.safe_load((ROOT / "docker/otel/collector.yaml").read_text(encoding="utf-8"))
JAEGER = yaml.safe_load((ROOT / "docker/otel/jaeger.yaml").read_text(encoding="utf-8"))
COMPOSE = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
SERVICES = COMPOSE["services"]
GATEWAY_CONFIG = yaml.safe_load((ROOT / "docker/litellm/config.yaml").read_text(encoding="utf-8"))
OBSERVABILITY = ("otel-collector", "jaeger", "prometheus")

# Keys that carry, or could carry, content. None may be on the collector's allow-list.
CONTENT_KEYS = {
    "url.full",
    "url.path",
    "url.query",
    "http.target",
    "http.url",
    "user_agent.original",
    "client.address",
    "db.statement.parameters",
    "exception.message",
    "exception.stacktrace",
    "error.message",
    "gen_ai.input.messages",
    "gen_ai.output.messages",
    "gen_ai.prompt",
    "gen_ai.completion",
    "gen_ai.system_instructions",
    "gen_ai.tool.definitions",
    "llm.prompts",
    "metadata.user_api_key_alias",
}


def pipeline(name: str) -> dict:
    return COLLECTOR["service"]["pipelines"][name]


def test_the_collector_receives_otlp_http_only_and_exports_only_to_the_viewers():
    assert COLLECTOR["receivers"] == {"otlp": {"protocols": {"http": {"endpoint": "0.0.0.0:4318"}}}}
    assert set(COLLECTOR["exporters"]) == {"otlp/jaeger", "otlp_http/prometheus"}
    assert COLLECTOR["exporters"]["otlp/jaeger"]["endpoint"] == "jaeger:4317"
    assert (
        COLLECTOR["exporters"]["otlp_http/prometheus"]["metrics_endpoint"]
        == "http://prometheus:9090/api/v1/otlp/v1/metrics"
    )
    assert set(COLLECTOR["service"]["pipelines"]) == {"traces", "metrics"}  # no logs pipeline
    assert pipeline("traces")["exporters"] == ["otlp/jaeger"]
    assert pipeline("metrics")["exporters"] == ["otlp_http/prometheus"]
    assert COLLECTOR["service"]["telemetry"]["metrics"]["level"] == "none"


def test_every_trace_loses_events_and_status_messages_and_unlisted_keys_before_export():
    processors = pipeline("traces")["processors"]
    for required in (
        "filter/drop_span_events",
        "transform/clear_status_message",
        "redaction/allow_list",
    ):
        assert required in processors
        assert processors.index(required) < processors.index("batch")
    assert COLLECTOR["processors"]["filter/drop_span_events"]["traces"]["spanevent"] == ["true"]
    statements = COLLECTOR["processors"]["transform/clear_status_message"]["trace_statements"]
    assert statements == [{"context": "span", "statements": ['set(span.status.message, "")']}]
    assert "redaction/allow_list" in pipeline("metrics")["processors"]


def test_the_collector_allow_list_is_an_allow_list_without_content_keys():
    redaction = COLLECTOR["processors"]["redaction/allow_list"]
    assert redaction["allow_all_keys"] is False
    allowed = set(redaction["allowed_keys"])
    assert not allowed & CONTENT_KEYS
    assert not any(
        key.startswith(("gen_ai.input", "gen_ai.output", "exception.")) for key in allowed
    )


def test_every_key_the_app_exports_survives_the_collector():
    """The app scrubs first; the collector must not silently drop what the app keeps."""
    allowed = set(COLLECTOR["processors"]["redaction/allow_list"]["allowed_keys"])
    app_keys = (
        telemetry.SERVICE_SPAN_KEYS
        | (
            telemetry.STRUCTURAL_SPAN_KEYS
            - {"http.request.method_original", "http.flavor", "net.peer.name", "net.peer.port"}
        )
        | {"outcome", "kind", "what"}
    )
    assert app_keys <= allowed, sorted(app_keys - allowed)


# The labels LiteLLM v1.112.3 puts on its metrics that carry no content (otel.py's
# VALID_METRIC_ATTRIBUTE_NAMES plus the token-type discriminator). Its `metadata.*` labels carry
# user, team, e-mail and client IP and must never pass.
GATEWAY_METRIC_LABELS = {
    "gen_ai.operation.name",
    "gen_ai.provider.name",
    "gen_ai.system",
    "gen_ai.request.model",
    "gen_ai.token.type",
}


def test_the_gateway_metric_labels_survive_and_its_metadata_labels_do_not():
    allowed = set(COLLECTOR["processors"]["redaction/allow_list"]["allowed_keys"])
    assert GATEWAY_METRIC_LABELS <= allowed, sorted(GATEWAY_METRIC_LABELS - allowed)
    assert not any(key.startswith(("metadata.", "hidden_params")) for key in allowed)


def test_jaeger_runs_the_viewer_only():
    assert JAEGER["service"]["extensions"] == ["jaeger_storage", "jaeger_query", "healthcheckv2"]
    assert JAEGER["service"]["pipelines"]["traces"]["receivers"] == ["otlp"]
    assert set(JAEGER["receivers"]["otlp"]["protocols"]) == {"grpc"}
    assert "ai" not in JAEGER["extensions"]["jaeger_query"]  # no MCP endpoint
    assert JAEGER["service"]["telemetry"]["metrics"]["level"] == "none"
    memory = JAEGER["extensions"]["jaeger_storage"]["backends"]["memstore"]["memory"]
    assert memory["max_traces"] <= 10_000


def test_the_observability_services_are_hardened_and_pinned():
    for name in OBSERVABILITY:
        service = SERVICES[name]
        assert set(service["profiles"]) == {"dev", "observability"}, name
        assert "@sha256:" in service["image"], name
        assert service["read_only"] is True, name
        assert service["cap_drop"] == ["ALL"], name
        assert service["security_opt"] == ["no-new-privileges:true"], name
        assert service.get("mem_limit"), name
        assert not service.get("secrets"), name
    assert not SERVICES["otel-collector"].get("environment")
    assert not SERVICES["prometheus"].get("environment")
    # Jaeger stores its own UI request spans unless its sampler is off (checked live; the config
    # file's telemetry.traces.level does not stop it).
    assert SERVICES["jaeger"]["environment"] == {"OTEL_TRACES_SAMPLER": "always_off"}
    for name in OBSERVABILITY:
        service = SERVICES[name]
        assert not service.get("secrets"), name
    assert "--web.enable-otlp-receiver" in SERVICES["prometheus"]["command"]
    assert not any(
        str(arg).startswith("--web.enable-remote-write")
        for arg in SERVICES["prometheus"]["command"]
    )


def test_the_gateway_records_no_message_content_and_exports_to_the_collector():
    settings = GATEWAY_CONFIG["litellm_settings"]
    assert settings["callbacks"] == ["otel"]
    assert settings["turn_off_message_logging"] is True
    environment = SERVICES["gateway"]["environment"]
    assert environment["OTEL_EXPORTER_OTLP_ENDPOINT"] == "http://otel-collector:4318"
    assert environment["OTEL_EXPORTER_OTLP_PROTOCOL"] == "http/protobuf"
    assert environment["OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"] == "NO_CONTENT"


def test_no_service_names_a_third_party_trace_sink():
    """LiteLLM adds an Arize Phoenix exporter next to `otel` when these are set."""
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    text += (ROOT / "gateway.env.example").read_text(encoding="utf-8")
    for marker in ("PHOENIX_", "LANGFUSE_", "LANGSMITH_", "OTEL_EXPORTER_OTLP_HEADERS"):
        assert marker not in text, marker


def test_the_app_exports_to_the_collector():
    assert SERVICES["app"]["environment"]["TELEMETRY_OTLP_ENDPOINT"] == "http://otel-collector:4318"
    assert SERVICES["app"]["depends_on"]["otel-collector"] == {"condition": "service_started"}
