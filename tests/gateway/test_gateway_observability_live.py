"""Live check of the telemetry stack: nothing but allow-listed ids and counts reaches the viewers.

Needs the `dev` profile up (the Gateway, the collector, Jaeger and Prometheus) and the Gateway
settings of tests/gatewaytest.py; run with `-m observability`. It sends a unique marker through
the Gateway (the model call may succeed or fail: the error path carries the most text), waits for
export, then searches everything Jaeger and Prometheus hold. Jaeger must hold no spans of its own
(they would bypass the collector), and every exported span attribute must be on the collector's
allow-list. RAG_TEST_JAEGER_URL and RAG_TEST_PROMETHEUS_URL override the loopback defaults.
"""

import os
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

pytestmark = pytest.mark.observability

ROOT = Path(__file__).resolve().parents[2]
JAEGER = os.environ.get("RAG_TEST_JAEGER_URL", "http://127.0.0.1:56686")
PROMETHEUS = os.environ.get("RAG_TEST_PROMETHEUS_URL", "http://127.0.0.1:59090")
ALLOWED = set(
    yaml.safe_load((ROOT / "docker/otel/collector.yaml").read_text(encoding="utf-8"))["processors"][
        "redaction/allow_list"
    ]["allowed_keys"]
)
WAIT_SECONDS = 60
PROMETHEUS_OWN_LABELS = {
    "__name__",
    "job",
    "instance",
    "le",
    "otel_scope_name",
    "otel_scope_version",
}


def jaeger_traces(client: httpx.Client, service: str) -> dict[str, Any]:
    now = datetime.now(UTC)
    params = {
        "query.service_name": service,
        "query.num_traces": 1000,
        "query.start_time_min": (now - timedelta(hours=2)).isoformat().replace("+00:00", "Z"),
        "query.start_time_max": (now + timedelta(minutes=1)).isoformat().replace("+00:00", "Z"),
    }
    response = client.get(f"{JAEGER}/api/v3/traces", params=params)
    return response.json() if response.status_code == 200 else {}


def spans(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        span
        for resource_spans in payload.get("result", {}).get("resourceSpans", [])
        for scope_spans in resource_spans.get("scopeSpans", [])
        for span in scope_spans.get("spans", [])
    ]


def test_no_marker_reaches_the_viewers_and_jaeger_traces_nothing_of_its_own(
    gateway: httpx.Client,
) -> None:
    marker = f"OBSMARKER{uuid.uuid4().hex[:10]}"
    started = time.time()
    gateway.post(
        "/v1/embeddings",
        json={"model": "embed", "input": [f"retention policy {marker}"]},
        timeout=60,
    )

    with httpx.Client(timeout=10) as viewers:
        # Wait until the Gateway's spans from this run have arrived (export is batched).
        found: list[dict[str, Any]] = []
        while time.time() - started < WAIT_SECONDS and not found:
            time.sleep(5)
            found = [
                span
                for span in spans(jaeger_traces(viewers, "rag-harness-gateway"))
                if int(span["startTimeUnixNano"]) >= int(started * 1e9) - 1_000_000_000
            ]
        assert found, "no Gateway span arrived in Jaeger: is the dev profile up?"

        services = viewers.get(f"{JAEGER}/api/v3/services").json()["services"]
        assert "jaeger" not in services, "Jaeger stored spans of its own, past the collector"

        text: list[str] = []
        keys: set[str] = set()
        for service in services:
            payload = jaeger_traces(viewers, service)
            text.append(str(payload))
            for span in spans(payload):
                assert not span.get("events"), span["name"]
                assert not span.get("status", {}).get("message"), span["name"]
                keys.update(attribute["key"] for attribute in span.get("attributes", []))
        unexpected = keys - ALLOWED - {"@jaeger@warnings"}
        assert not unexpected, sorted(unexpected)

        names = viewers.get(f"{PROMETHEUS}/api/v1/label/__name__/values").json()["data"]
        assert names, "Prometheus holds no metrics"
        # Label names: the allow-list with dots turned into underscores (Prometheus naming), plus
        # the ones Prometheus itself adds.
        labels = set(viewers.get(f"{PROMETHEUS}/api/v1/labels").json()["data"])
        allowed_labels = {key.replace(".", "_") for key in ALLOWED} | PROMETHEUS_OWN_LABELS
        assert labels <= allowed_labels, sorted(labels - allowed_labels)
        for name in names:
            series = viewers.get(f"{PROMETHEUS}/api/v1/series", params={"match[]": name})
            text.append(series.text)

    assert marker not in "\n".join(text)
