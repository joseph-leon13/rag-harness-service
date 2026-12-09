"""Startup check: the URL is a LiteLLM Gateway with a database and the needed aliases.

At most two requests, short timeouts, no retry loop (the orchestrator restarts the process).
Definitive refusals raise ConfigurationError; transport errors, timeouts and 5xx raise
ServiceUnavailableError. No message or exception carries the key or the URL.
"""

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

import httpx

from rag_harness_service.core.exceptions import ConfigurationError, ServiceUnavailableError

# The readiness body carries `litellm_version` (the Gateway config sets
# allow_public_health_readiness_details: true). The `x-litellm-version` header is NOT set on that
# route, only on model-API responses, so it cannot identify the Gateway here.
VERSION_FIELD = "litellm_version"
_VERSION_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,63}")
# `db` values that mean "configured but not working": a stalled connection is as unusable as a
# disconnected one.
_DB_BROKEN = frozenset({"disconnected", "stalled"})
_CONNECT_TIMEOUT_SECONDS = 3.0
_TOTAL_TIMEOUT_SECONDS = 10.0


@dataclass(frozen=True)
class GatewayReport:
    version: str
    aliases: tuple[str, ...]


def _health_root(base_url: str) -> str:
    root = base_url.rstrip("/")
    return root.removesuffix("/v1")


def _unavailable(what: str, detail: str) -> ServiceUnavailableError:
    return ServiceUnavailableError(f"The model Gateway is unavailable ({what}: {detail}).")


def _offered_text(offered: Collection[str]) -> str:
    return ", ".join(sorted(offered)) or "(none)"


async def _get(client: httpx.AsyncClient, url: str, what: str, **kwargs: Any) -> httpx.Response:
    try:
        response = await client.get(url, **kwargs)
    except httpx.TimeoutException:
        raise _unavailable(what, "timeout") from None
    except httpx.HTTPError as exc:
        raise _unavailable(what, type(exc).__name__) from None
    if response.status_code >= 500:
        hint = (
            "; the Gateway database is not connected or the Gateway is still starting"
            if what == "readiness"
            else ""
        )
        raise _unavailable(what, f"HTTP {response.status_code}{hint}")
    return response


def _json(response: httpx.Response, what: str) -> Any:
    try:
        return response.json()
    except ValueError:
        raise ConfigurationError(
            f"The Gateway {what} response is not JSON; GATEWAY_BASE_URL does not look like a "
            "LiteLLM Gateway."
        ) from None


def _check_readiness(response: httpx.Response) -> str:
    if response.status_code != 200:
        raise ConfigurationError(
            f"The Gateway readiness check answered HTTP {response.status_code}; "
            "GATEWAY_BASE_URL does not look like a LiteLLM Gateway."
        )
    body = _json(response, "readiness")
    raw_version = body.get(VERSION_FIELD) if isinstance(body, dict) else None
    # Compared as a plain string without a leading `v` (the image tag is `v1.112.3`, the Gateway
    # reports `1.112.3`).
    version = raw_version.strip().removeprefix("v") if isinstance(raw_version, str) else ""
    if not _VERSION_PATTERN.fullmatch(version):
        raise ConfigurationError(
            f"The readiness response has no usable {VERSION_FIELD}: GATEWAY_BASE_URL is not a "
            "LiteLLM Gateway (or its allow_public_health_readiness_details is off)."
        )
    if body.get("status") != "healthy":
        raise ConfigurationError("The Gateway reports that it is not healthy.")
    database = body.get("db")
    if database == "connected":
        return version
    if isinstance(database, str) and database.lower() == "not connected":
        raise ConfigurationError(
            "The Gateway has no database; virtual keys need one (configure DATABASE_URL on it)."
        )
    if isinstance(database, str) and database.lower() in _DB_BROKEN:
        raise ConfigurationError(f"The Gateway database is not connected (it reports {database}).")
    raise ConfigurationError("The Gateway database is not connected.")


def _check_models(response: httpx.Response, required: Mapping[str, str]) -> tuple[str, ...]:
    if response.status_code in (401, 403):
        raise ConfigurationError(
            f"The Gateway rejected the service key (HTTP {response.status_code}) on /models."
        )
    if response.status_code != 200:
        raise ConfigurationError(f"The Gateway /models check answered HTTP {response.status_code}.")
    body = _json(response, "/models")
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, list):
        raise ConfigurationError("The Gateway /models response has no data list.")
    offered = tuple(
        sorted(
            {
                item["id"]
                for item in data
                if isinstance(item, dict) and isinstance(item.get("id"), str)
            }
        )
    )
    missing = [(setting, alias) for setting, alias in required.items() if alias not in offered]
    if missing:
        listed = "; ".join(f"{setting}={alias!r}" for setting, alias in missing)
        raise ConfigurationError(
            f"The Gateway does not offer these configured aliases: {listed}. "
            f"Offered: {_offered_text(offered)}."
        )
    return offered


async def verify_gateway(
    base_url: str,
    api_key: str,
    required: Collection[str] | Mapping[str, str],
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> GatewayReport:
    """Verifies the Gateway; `required` is aliases, or {setting name: alias} to name the setting."""
    if (
        not api_key
        or not api_key.isascii()
        or not api_key.isprintable()
        or api_key != api_key.strip()
    ):
        # Checked before any request: such a key is unusable as a header, and the HTTP stack logs
        # header values at DEBUG. The key is never echoed.
        raise ConfigurationError(
            "GATEWAY_API_KEY is empty or contains whitespace, control or non-ASCII characters."
        )
    required_map = (
        dict(required) if isinstance(required, Mapping) else {f"alias {a}": a for a in required}
    )
    timeout = httpx.Timeout(_TOTAL_TIMEOUT_SECONDS, connect=_CONNECT_TIMEOUT_SECONDS)
    async with httpx.AsyncClient(
        transport=transport, timeout=timeout, trust_env=False, follow_redirects=False
    ) as client:
        readiness = await _get(client, f"{_health_root(base_url)}/health/readiness", "readiness")
        version = _check_readiness(readiness)
        models = await _get(
            client,
            f"{base_url.rstrip('/')}/models",
            "/models",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        aliases = _check_models(models, required_map)
    return GatewayReport(version=version, aliases=aliases)
