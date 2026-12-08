"""gateway-bootstrap: register the scoped virtual keys of docker/litellm/keys.yaml, then verify.

A one-shot (`python -m rag_harness_service.gateway.bootstrap`) run by Compose after the Gateway is
healthy. For each key in the policy it reads the key VALUE from a Compose secret file, looks the
key up on the Gateway with the master key, creates it when absent or updates it when it differs,
and then reads it back: every policy field must be present and equal, or the run fails (exit 2).
Re-running changes nothing once the Gateway matches the policy.

It holds the master key, so it is deliberately small and strict: the policy is validated here
(not only in tests), a scoped key may never equal the master key, the routes it may grant are a
fixed three-path set, and output is names, counts and class names only, never a key value. The
lookup sends the SHA-256 of a key (the Gateway accepts it), so no raw key ever sits in a URL.
"""

import hashlib
import ipaddress
import math
import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import yaml

EXIT_OK = 0
EXIT_ERROR = 2

# The only routes a scoped key may be granted: chat, embeddings and the model list.
ALLOWED_ROUTES = frozenset({"/v1/chat/completions", "/v1/embeddings", "/v1/models"})
MIN_KEY_LENGTH = 16  # the Gateway refuses a caller-chosen key shorter than this
MASTER_KEY_SECRET = "gateway_master_key"
DEFAULT_URL = "http://gateway:4000"
DEFAULT_POLICY_PATH = "/etc/rag-gateway/keys.yaml"
DEFAULT_SECRETS_DIR = "/run/secrets"
MANAGED_BY = "rag-gateway-bootstrap"
_NAME = re.compile(r"[a-z][a-z0-9-]{0,62}")
_SECRET_NAME = re.compile(r"[a-z][a-z0-9_]{0,62}")
_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_DURATION = re.compile(r"[1-9][0-9]{0,3}(s|m|h|d|mo)")
_HOST_LABEL = re.compile(r"[a-z][a-z0-9-]{0,62}")
_TIMEOUT = httpx.Timeout(10.0, connect=3.0)
_FALLBACK = (
    "If this Gateway does not accept a caller-chosen key value, register the keys with a host "
    "script instead (GATEWAY-PLAN D7, option C)."
)
_DUPLICATE_HINT = " A key with this alias or value may already exist outside the policy."


class BootstrapError(Exception):
    """A refusal. The message names fields and statuses; it never carries a key or a URL."""


@dataclass(frozen=True)
class KeyPolicy:
    name: str
    secret: str
    models: tuple[str, ...]
    allowed_routes: tuple[str, ...]
    max_budget: float
    budget_duration: str


@dataclass(frozen=True)
class BootstrapReport:
    created: tuple[str, ...]
    updated: tuple[str, ...]
    unchanged: tuple[str, ...]


def _string_list(value: Any, field: str, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise BootstrapError(f"{where}: {field} must be a non-empty list")
    items = tuple(value)
    if not all(isinstance(item, str) for item in items) or len(set(items)) != len(items):
        raise BootstrapError(f"{where}: {field} must hold unique strings")
    return items


def _parse_key(raw: Any, index: int) -> KeyPolicy:
    where = f"keys[{index}]"
    if not isinstance(raw, dict):
        raise BootstrapError(f"{where} must be a mapping")
    unknown = set(raw) - {
        "name",
        "secret",
        "models",
        "allowed_routes",
        "max_budget",
        "budget_duration",
    }
    if unknown:
        raise BootstrapError(f"{where}: unknown fields {sorted(map(str, unknown))}")
    name, secret = raw.get("name"), raw.get("secret")
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise BootstrapError(f"{where}: name must match {_NAME.pattern}")
    if not isinstance(secret, str) or not _SECRET_NAME.fullmatch(secret):
        raise BootstrapError(f"{where}: secret must be a plain secret file name")
    if secret == MASTER_KEY_SECRET:
        raise BootstrapError(f"{where}: a scoped key cannot be sourced from the master key secret")
    models = _string_list(raw.get("models"), "models", where)
    if not all(_MODEL.fullmatch(model) for model in models):
        raise BootstrapError(f"{where}: models must be explicit alias names (no wildcard)")
    routes = _string_list(raw.get("allowed_routes"), "allowed_routes", where)
    if not set(routes) <= ALLOWED_ROUTES:
        raise BootstrapError(f"{where}: allowed_routes must be within {sorted(ALLOWED_ROUTES)}")
    budget = raw.get("max_budget")
    if (
        isinstance(budget, bool)
        or not isinstance(budget, (int, float))
        or not math.isfinite(budget)
        or budget <= 0
    ):
        raise BootstrapError(f"{where}: max_budget must be a positive number")
    duration = raw.get("budget_duration")
    if not isinstance(duration, str) or not _DURATION.fullmatch(duration):
        raise BootstrapError(f"{where}: budget_duration must look like 30d")
    return KeyPolicy(name, secret, models, routes, float(budget), duration)


def load_policy(path: Path) -> tuple[KeyPolicy, ...]:
    """Parses and validates keys.yaml; any deviation is a refusal, not a warning."""
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise BootstrapError(f"cannot read the key policy ({type(exc).__name__})") from None
    if not isinstance(document, dict) or document.get("version") != 1:
        raise BootstrapError("the key policy must be a mapping with version: 1")
    if set(document) != {"version", "keys"}:
        raise BootstrapError("the key policy holds only 'version' and 'keys'")
    raw_keys = document["keys"]
    if not isinstance(raw_keys, list) or not raw_keys:
        raise BootstrapError("the key policy lists no keys")
    keys = tuple(_parse_key(raw, index) for index, raw in enumerate(raw_keys))
    for field in ("name", "secret"):
        values = [getattr(key, field) for key in keys]
        if len(set(values)) != len(values):
            raise BootstrapError(f"key policy {field} values must be unique")
    return keys


def _read_secret(secrets_dir: Path, name: str) -> str:
    try:
        text = (secrets_dir / name).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise BootstrapError(f"cannot read secret '{name}' ({type(exc).__name__})") from None
    return text.rstrip("\r\n")


def _check_key_value(value: str, what: str) -> None:
    if (
        not value.isascii()
        or not value.isprintable()
        or value != value.strip()
        or " " in value
        or not value.startswith("sk-")
        or len(value) < MIN_KEY_LENGTH
    ):
        raise BootstrapError(
            f"{what} must be printable ASCII without spaces, start with 'sk-' and be at least "
            f"{MIN_KEY_LENGTH} characters"
        )


def check_gateway_url(url: str) -> str:
    """The master key travels to this URL: https anywhere, plain http only on loopback or a
    single-label host name; no userinfo, query, fragment or path."""
    try:
        parts = urlsplit(url)
        host = parts.hostname
    except ValueError:
        raise BootstrapError("GATEWAY_BOOTSTRAP_URL is not a valid URL") from None
    if parts.scheme not in ("http", "https") or not host:
        raise BootstrapError("GATEWAY_BOOTSTRAP_URL must be an http(s) URL")
    if (
        parts.username
        or parts.password
        or parts.query
        or parts.fragment
        or parts.path not in ("", "/")
    ):
        raise BootstrapError("GATEWAY_BOOTSTRAP_URL must be a bare origin")
    if parts.scheme == "http" and not _plain_http_host_is_safe(host):
        raise BootstrapError(
            "GATEWAY_BOOTSTRAP_URL: plain http is allowed only for a loopback address or a "
            "single-label host name"
        )
    return url.rstrip("/")


def _plain_http_host_is_safe(host: str) -> bool:
    """Plain http only for a canonical loopback IP literal or a single-label NAME.

    Integer, hex, octal and short forms (`2130706433`, `0x7f000001`, `0177000001`, `127.1`) mean
    different things to different resolvers (inet_aton reads a leading 0 as octal), so none of
    them is accepted: the only numeric hosts are what `ipaddress.ip_address` parses strictly
    (dotted-quad IPv4, IPv6) and they must be loopback."""
    if _HOST_LABEL.fullmatch(host):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback


def _request(
    client: httpx.Client, method: str, url: str, master_key: str | None, what: str, **kwargs: Any
) -> httpx.Response:
    """One Gateway call; `master_key=None` sends no credential (readiness needs none)."""
    headers = {"Authorization": f"Bearer {master_key}"} if master_key else {}
    try:
        response = client.request(method, url, headers=headers, **kwargs)
    except httpx.TimeoutException:
        raise BootstrapError(f"{what}: the Gateway timed out") from None
    except httpx.HTTPError as exc:
        raise BootstrapError(f"{what}: Gateway request failed ({type(exc).__name__})") from None
    if response.status_code in (401, 403):
        raise BootstrapError(
            f"{what}: the Gateway rejected the master key (HTTP {response.status_code})"
        )
    return response


def _json_object(response: httpx.Response, what: str) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError:
        raise BootstrapError(f"{what}: the response is not JSON") from None
    if not isinstance(body, dict):
        raise BootstrapError(f"{what}: the response is not a JSON object")
    return body


def _check_ready(client: httpx.Client, base: str) -> None:
    response = _request(client, "GET", f"{base}/health/readiness", None, "readiness")
    if response.status_code != 200:
        raise BootstrapError(f"readiness: the Gateway answered HTTP {response.status_code}")
    body = _json_object(response, "readiness")
    if body.get("status") != "healthy":
        raise BootstrapError("readiness: the Gateway reports that it is not healthy")
    if body.get("db") != "connected":
        raise BootstrapError("readiness: the Gateway database is not connected")
    version = body.get("litellm_version")
    if not isinstance(version, str) or not version:
        raise BootstrapError(
            "readiness: no litellm_version in the response; this is not the expected Gateway "
            "(general_settings.allow_public_health_readiness_details must be true)"
        )


def key_digest(value: str) -> str:
    """The identifier the Gateway accepts in place of the raw key (the SHA-256 hex digest)."""
    return hashlib.sha256(value.encode()).hexdigest()


def _lookup(client: httpx.Client, base: str, master_key: str, value: str) -> dict[str, Any] | None:
    response = _request(
        client,
        "GET",
        f"{base}/key/info",
        master_key,
        "key lookup",
        params={"key": key_digest(value)},
    )
    if response.status_code == 404:
        return None
    if response.status_code != 200:
        raise BootstrapError(f"key lookup: the Gateway answered HTTP {response.status_code}")
    info = _json_object(response, "key lookup").get("info")
    if not isinstance(info, dict):
        raise BootstrapError("key lookup: the response carries no 'info' object")
    return info


def differences(info: Mapping[str, Any], policy: KeyPolicy) -> list[str]:
    """Policy fields that are missing from, or unequal in, the Gateway's view of the key."""
    wrong: list[str] = []

    def is_list_of_str(value: Any) -> bool:
        return isinstance(value, list) and all(isinstance(item, str) for item in value)

    if info.get("key_alias") != policy.name:
        wrong.append("key_alias")
    models = info.get("models")
    if not is_list_of_str(models) or sorted(models) != sorted(policy.models):
        wrong.append("models")
    routes = info.get("allowed_routes")
    if not is_list_of_str(routes) or sorted(routes) != sorted(policy.allowed_routes):
        wrong.append("allowed_routes")
    budget = info.get("max_budget")
    if (
        isinstance(budget, bool)
        or not isinstance(budget, (int, float))
        or float(budget) != policy.max_budget
    ):
        wrong.append("max_budget")
    if info.get("budget_duration") != policy.budget_duration:
        wrong.append("budget_duration")
    return wrong


def _policy_body(policy: KeyPolicy, value: str) -> dict[str, Any]:
    return {
        "key": value,
        "key_alias": policy.name,
        "models": list(policy.models),
        "allowed_routes": list(policy.allowed_routes),
        "max_budget": policy.max_budget,
        "budget_duration": policy.budget_duration,
        "metadata": {"managed_by": MANAGED_BY, "policy_key": policy.name},
    }


def _write(
    client: httpx.Client, base: str, master_key: str, path: str, body: dict[str, Any], what: str
) -> None:
    response = _request(client, "POST", f"{base}{path}", master_key, what, json=body)
    if response.status_code != 200:
        hint = f" {_FALLBACK}{_DUPLICATE_HINT}" if path == "/key/generate" else ""
        raise BootstrapError(
            f"{what}: the Gateway rejected it (HTTP {response.status_code}).{hint}"
        )


def _verify_active(info: Mapping[str, Any], name: str) -> None:
    if info.get("status") != "active":
        raise BootstrapError(
            f"key '{name}' exists but its status is not active; the bootstrap does not revive keys"
        )


def _register(
    client: httpx.Client, base: str, master_key: str, policy: KeyPolicy, value: str
) -> str:
    info = _lookup(client, base, master_key, value)
    if info is None:
        _write(
            client,
            base,
            master_key,
            "/key/generate",
            _policy_body(policy, value),
            f"create '{policy.name}'",
        )
        outcome = "created"
    else:
        _verify_active(info, policy.name)
        if not differences(info, policy):
            return "unchanged"
        _write(
            client,
            base,
            master_key,
            "/key/update",
            _policy_body(policy, value),
            f"update '{policy.name}'",
        )
        outcome = "updated"
    after = _lookup(client, base, master_key, value)
    if after is None:
        raise BootstrapError(f"read-back of '{policy.name}': the key is not found after {outcome}")
    wrong = differences(after, policy)
    if wrong:
        raise BootstrapError(
            f"read-back of '{policy.name}' differs from the policy in: {', '.join(wrong)}"
        )
    return outcome


def run_bootstrap(
    policy: Sequence[KeyPolicy],
    *,
    master_key: str,
    key_values: Mapping[str, str],
    base_url: str,
    transport: httpx.BaseTransport | None = None,
) -> BootstrapReport:
    """Registers every policy key. `key_values` maps a secret file name to its key value."""
    base = check_gateway_url(base_url)
    _check_key_value(master_key, "the master key")
    seen: dict[str, str] = {}
    for key in policy:
        value = key_values.get(key.secret)
        if value is None:
            raise BootstrapError(f"no value for secret '{key.secret}'")
        _check_key_value(value, f"the value of secret '{key.secret}'")
        if value == master_key:
            raise BootstrapError(f"secret '{key.secret}' holds the master key; refusing")
        if value in seen:
            raise BootstrapError(f"secrets '{seen[value]}' and '{key.secret}' hold the same key")
        seen[value] = key.secret
    outcomes: dict[str, list[str]] = {"created": [], "updated": [], "unchanged": []}
    with httpx.Client(
        transport=transport, timeout=_TIMEOUT, trust_env=False, follow_redirects=False
    ) as client:
        _check_ready(client, base)
        for key in policy:
            outcomes[_register(client, base, master_key, key, key_values[key.secret])].append(
                key.name
            )
    return BootstrapReport(
        tuple(outcomes["created"]), tuple(outcomes["updated"]), tuple(outcomes["unchanged"])
    )


def main(argv: Sequence[str] | None = None, *, transport: httpx.BaseTransport | None = None) -> int:
    del argv  # configuration is environment only; there are no flags
    try:
        policy = load_policy(Path(os.environ.get("GATEWAY_POLICY_PATH") or DEFAULT_POLICY_PATH))
        secrets_dir = Path(os.environ.get("RAG_SECRETS_DIR") or DEFAULT_SECRETS_DIR)
        master_key = _read_secret(secrets_dir, MASTER_KEY_SECRET)
        values = {key.secret: _read_secret(secrets_dir, key.secret) for key in policy}
        report = run_bootstrap(
            policy,
            master_key=master_key,
            key_values=values,
            base_url=os.environ.get("GATEWAY_BOOTSTRAP_URL") or DEFAULT_URL,
            transport=transport,
        )
    except BootstrapError as exc:
        print(f"gateway-bootstrap: refused: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except Exception as exc:  # noqa: BLE001 - class only: an unexpected message can carry anything
        print(f"gateway-bootstrap: unexpected error: {type(exc).__name__}", file=sys.stderr)
        return EXIT_ERROR
    total = len(report.created) + len(report.updated) + len(report.unchanged)
    print(
        f"gateway-bootstrap: {total} keys; created {list(report.created)}; "
        f"updated {list(report.updated)}; unchanged {list(report.unchanged)}"
    )
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
