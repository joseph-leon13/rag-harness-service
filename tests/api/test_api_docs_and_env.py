"""Docs endpoints are development-only; .env.example must load as shipped."""

from pathlib import Path

import pytest

from rag_harness_service.container import create_app
from rag_harness_service.core.config import Environment, Settings
from tests.api.conftest import RigFactory
from tests.fakes import make_settings

ROOT = Path(__file__).resolve().parents[2]
PRODUCTION_SECRET = "p" * 8 + "Zk9-unit-test-secret-value-0123456789"


async def test_openapi_is_served_in_development(make_rig: RigFactory) -> None:
    rig = await make_rig()
    assert (await rig.client.get("/openapi.json")).status_code == 200
    assert (await rig.client.get("/docs")).status_code == 200


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
async def test_docs_are_not_served_in_production(make_rig: RigFactory, path: str) -> None:
    rig = await make_rig(environment="production", jwt_secret=PRODUCTION_SECRET)
    assert (await rig.client.get(path)).status_code == 404


def test_openapi_method_still_works_when_docs_are_disabled() -> None:
    app = create_app(make_settings(environment="production", jwt_secret=PRODUCTION_SECRET))
    assert any(path.startswith("/api/v1") for path in app.openapi()["paths"])


def test_unedited_env_example_loads_in_development() -> None:
    settings = Settings(_env_file=ROOT / ".env.example")
    assert settings.environment is Environment.DEVELOPMENT
    assert settings.jwt_secret is None
