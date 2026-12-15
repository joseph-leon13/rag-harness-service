"""Fixtures for the live Gateway smoke test: skipped unless a Gateway is configured."""

from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from tests.gatewaytest import (
    RECORD_PATH,
    GatewayTarget,
    gateway_marker_selected,
    load_gateway_target,
    write_observations,
)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Marker-gated: these tests talk to a live Gateway, so a plain run skips them.

    `.env.test` may name a Gateway that is not up (the Postgres-only workflow), and a connection
    error in the default suite would be noise. `-m gateway` opts in; `-m upstream` opts in to the
    tests that also need real models behind the Gateway.
    """
    markexpr = config.getoption("markexpr") or ""
    for marker, reason in (
        ("gateway", "live Gateway smoke test: run with -m gateway"),
        ("upstream", "real-model smoke test: start the models, then run with -m upstream"),
        (
            "observability",
            "live telemetry check: start the dev profile, then run with -m observability",
        ),
    ):
        if gateway_marker_selected(markexpr, marker):
            continue
        skip = pytest.mark.skip(reason=reason)
        for item in items:
            if item.get_closest_marker(marker):
                item.add_marker(skip)


@pytest.fixture(scope="session")
def gateway_target() -> GatewayTarget:
    target = load_gateway_target()
    if target is None:
        pytest.skip(
            "Gateway smoke tests need RAG_TEST_GATEWAY_URL and RAG_TEST_GATEWAY_API_KEY "
            "(environment or .env.test; run scripts/make_dev_secrets.py and start the Gateway)"
        )
    return target


@pytest.fixture(scope="session")
def observed(gateway_target: GatewayTarget) -> Iterator[dict[str, Any]]:
    """What the run saw, keyed by case; written to RECORD_PATH only when recording is on."""
    seen: dict[str, Any] = {}
    yield seen
    if gateway_target.record and seen:
        write_observations(RECORD_PATH, seen)


@pytest.fixture(scope="session")
def gateway(gateway_target: GatewayTarget) -> Iterator[httpx.Client]:
    """A client for the Gateway root carrying the scoped service key (never the master key)."""
    with httpx.Client(
        base_url=gateway_target.url,
        headers={"Authorization": f"Bearer {gateway_target.api_key}"},
        timeout=httpx.Timeout(60.0),
        trust_env=False,  # the smoke must not be redirected by an ambient proxy
        follow_redirects=False,
    ) as client:
        yield client
