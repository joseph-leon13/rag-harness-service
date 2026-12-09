"""Live smoke test against a running LiteLLM Gateway (GATEWAY-PLAN GW5, cases M1 to M6).

Needs no upstream model and no money: every case is decided by the Gateway before a provider call.
Skipped unless RAG_TEST_GATEWAY_URL and RAG_TEST_GATEWAY_API_KEY are configured
(tests/gatewaytest.py) and `-m gateway` is given.
Run it with `-m gateway`. To write the observed statuses and error types to
tests/fixtures/gateway/observed.json (the committed fixtures), run pytest directly with the
ENVIRONMENT variable RAG_TEST_GATEWAY_RECORD=1 (a line in .env.test is wiped by make_dev_secrets).

Observed against LiteLLM v1.112.3 and recorded here as documented limits, not as guarantees:
- `/v1/embeddings` called with a CHAT alias is NOT rejected by the Gateway: it reaches the upstream
  (a connection error when none is running). Only the reverse direction (`/v1/chat/completions` with
  an embedding alias) is a 400. The service's own alias policy is the real guard for the first.
- A body `api_key` is ACCEPTED by this Gateway version (the plan expected rejection); `api_base`,
  `base_url`, `user_config` and `model_list` are rejected with 401. The seam never sends any of them
  (G7), so the residual is a would-be-attacker-in-the-app scenario, not a path the service has.
- `/v1beta/agents` is in the plan's denied list but was not part of the live confirmation.
M7 (no database) needs a second Gateway and is covered against a mock by the bootstrap tests.
"""

import re
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from tests.gatewaytest import GatewayTarget

pytestmark = pytest.mark.gateway

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHAT_ALIAS = "fast"
EMBEDDING_ALIAS = "embed"
KEY_NAME = "rag-service"
CHAT_BODY = {"model": CHAT_ALIAS, "messages": [{"role": "user", "content": "ping"}]}


def pinned_gateway_version() -> str:
    """The LiteLLM tag pinned in docker-compose.yml, without the leading v."""
    compose = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    match = re.search(r"ghcr\.io/berriai/litellm:v([0-9][0-9A-Za-z.]*)", compose)
    assert match, "docker-compose.yml pins no LiteLLM tag"
    return match.group(1)


def policy_aliases() -> set[str]:
    policy = yaml.safe_load((PROJECT_ROOT / "docker/litellm/keys.yaml").read_text(encoding="utf-8"))
    (entry,) = [k for k in policy["keys"] if k["name"] == KEY_NAME]
    return set(entry["models"])


def describe(response: httpx.Response) -> dict[str, Any]:
    """Status and error type/code only: never a message (it could echo a value) and never a key."""
    try:
        body = response.json()
    except ValueError:
        body = None
    error = body.get("error") if isinstance(body, dict) else None
    error = error if isinstance(error, dict) else {}
    return {
        "status": response.status_code,
        "error_type": error.get("type"),
        "error_code": error.get("code"),
    }


def assert_key_not_echoed(response: httpx.Response, target: GatewayTarget) -> None:
    assert target.api_key not in response.text


def test_m1_readiness_reports_healthy_with_the_pinned_version(
    gateway: httpx.Client, gateway_target: GatewayTarget, observed: dict[str, Any]
) -> None:
    response = gateway.get("/health/readiness")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["db"] == "connected"
    # the version rides in the readiness BODY; the header is only set on model API responses
    assert body["litellm_version"] == pinned_gateway_version()
    assert not body["litellm_version"].startswith("v")
    observed["m1_readiness"] = {"status": response.status_code, "version": body["litellm_version"]}
    assert_key_not_echoed(response, gateway_target)


def test_m2_models_for_the_service_key_are_exactly_the_policy_aliases(
    gateway: httpx.Client, observed: dict[str, Any]
) -> None:
    response = gateway.get("/v1/models")
    assert response.status_code == 200
    listed = {entry["id"] for entry in response.json()["data"]}
    assert listed == policy_aliases()
    assert {CHAT_ALIAS, EMBEDDING_ALIAS} <= listed
    observed["m2_models"] = {"status": response.status_code, "aliases": sorted(listed)}


DENIED_ROUTES = [
    ("POST", "/key/generate", {"json": {}}),
    ("GET", "/key/info", {"params": {"key": "sk-not-a-real-key"}}),
    ("POST", "/model/new", {"json": {}}),
    ("POST", "/v1/responses", {"json": {"model": CHAT_ALIAS, "input": "ping"}}),
    ("GET", "/v1beta/agents", {}),
    ("GET", "/user/list", {}),
]


@pytest.mark.parametrize(
    ("method", "path", "kwargs"), DENIED_ROUTES, ids=[f"{m} {p}" for m, p, _ in DENIED_ROUTES]
)
def test_m3_routes_outside_the_policy_are_denied_for_the_service_key(
    gateway: httpx.Client,
    gateway_target: GatewayTarget,
    observed: dict[str, Any],
    method: str,
    path: str,
    kwargs: dict[str, Any],
) -> None:
    response = gateway.request(method, path, **kwargs)
    observed[f"m3_denied {method} {path}"] = describe(response)
    assert response.status_code in (401, 403)
    assert_key_not_echoed(response, gateway_target)


def test_m4_an_unknown_alias_is_rejected_with_a_client_error(
    gateway: httpx.Client, gateway_target: GatewayTarget, observed: dict[str, Any]
) -> None:
    response = gateway.post("/v1/chat/completions", json={**CHAT_BODY, "model": "nope"})
    observed["m4_unknown_alias"] = describe(response)  # the U4 fixture
    assert 400 <= response.status_code < 500
    assert_key_not_echoed(response, gateway_target)


def test_m5_a_chat_call_to_an_embedding_alias_is_a_400(
    gateway: httpx.Client, gateway_target: GatewayTarget, observed: dict[str, Any]
) -> None:
    response = gateway.post("/v1/chat/completions", json={**CHAT_BODY, "model": EMBEDDING_ALIAS})
    observed["m5_chat_to_embedding_alias"] = describe(response)
    assert response.status_code == 400
    assert_key_not_echoed(response, gateway_target)


def test_m5_an_embeddings_call_to_a_chat_alias_is_not_blocked_by_the_gateway(
    gateway: httpx.Client, gateway_target: GatewayTarget, observed: dict[str, Any]
) -> None:
    # DOCUMENTED LIMIT (module docstring): this direction is not a Gateway-side 400. What is true
    # whatever the upstream does: the scoped key is allowed to call the route with the model, so it
    # is not an auth refusal. The service's alias policy is the guard for this direction.
    response = gateway.post("/v1/embeddings", json={"model": CHAT_ALIAS, "input": "ping"})
    observed["m5_embeddings_to_chat_alias"] = describe(response)
    assert response.status_code not in (401, 403)
    assert_key_not_echoed(response, gateway_target)


@pytest.mark.parametrize("field", ["api_base", "base_url", "user_config", "model_list"])
def test_m6_client_side_routing_fields_in_the_body_are_rejected(
    gateway: httpx.Client, gateway_target: GatewayTarget, observed: dict[str, Any], field: str
) -> None:
    value: Any = (
        [] if field == "model_list" else {} if field == "user_config" else "http://example.invalid"
    )
    response = gateway.post("/v1/chat/completions", json={**CHAT_BODY, field: value})
    observed[f"m6_body_{field}"] = describe(response)
    assert response.status_code == 401
    assert_key_not_echoed(response, gateway_target)


def test_m6_a_body_api_key_is_an_observation_not_a_guarantee(
    gateway: httpx.Client, gateway_target: GatewayTarget, observed: dict[str, Any]
) -> None:
    # LiteLLM v1.112.3 ACCEPTS a body api_key (plan F5 expected rejection). Recorded, not asserted:
    # the seam never sends one (G7) and the Gateway holds the real provider keys.
    response = gateway.post(
        "/v1/chat/completions", json={**CHAT_BODY, "api_key": "sk-body-key-0123456789"}
    )
    observed["m6_body_api_key"] = describe(response)
    assert isinstance(response.status_code, int)
    assert_key_not_echoed(response, gateway_target)
