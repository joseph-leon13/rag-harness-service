"""Docs endpoints are development-only; .env.example must load as shipped."""

from pathlib import Path

import pytest

from rag_harness_service.container import create_app
from rag_harness_service.core.config import Environment, Settings
from tests.api.conftest import RigFactory
from tests.fakes import FakeModelProvider, make_settings

ROOT = Path(__file__).resolve().parents[2]
PRODUCTION_SECRET = "p" * 8 + "Zk9-unit-test-secret-value-0123456789"


async def test_openapi_is_served_in_development(make_rig: RigFactory) -> None:
    rig = await make_rig()
    assert (await rig.client.get("/openapi.json")).status_code == 200
    assert (await rig.client.get("/docs")).status_code == 200


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
async def test_docs_are_not_served_in_production(make_rig: RigFactory, path: str) -> None:
    rig = await make_rig(
        environment="production", jwt_secret=PRODUCTION_SECRET, allow_ephemeral_storage=True
    )
    assert (await rig.client.get(path)).status_code == 404


def test_openapi_method_still_works_when_docs_are_disabled() -> None:
    app = create_app(
        make_settings(
            environment="production", jwt_secret=PRODUCTION_SECRET, allow_ephemeral_storage=True
        ),
        model_provider=FakeModelProvider(),
    )
    assert any(path.startswith("/api/v1") for path in app.openapi()["paths"])


def test_unedited_env_example_loads_in_development() -> None:
    settings = Settings(_env_file=ROOT / ".env.example")
    assert settings.environment is Environment.DEVELOPMENT
    assert settings.jwt_secret is None


PRODUCTION = {"environment": "production", "jwt_secret": PRODUCTION_SECRET}
PRODUCTION_POSTGRES = {
    **PRODUCTION,
    "storage_backend": "postgres",
    "checkpointer": "postgres",
    "database_url": "postgresql://rag_app@db.invalid:5432/rag",
    "database_password": "pw-from-secret-file",
}


@pytest.mark.parametrize(
    "backends",
    [
        {},  # both in-memory (the defaults)
        {"storage_backend": "postgres"},  # a Postgres store with in-memory checkpoints
        {"checkpointer": "postgres"},  # in-memory store with Postgres checkpoints
    ],
)
def test_production_refuses_any_in_memory_backend_unless_ephemeral_storage_is_allowed(
    backends: dict,
) -> None:
    from pydantic import ValidationError

    database = {k: v for k, v in PRODUCTION_POSTGRES.items() if k.startswith("database")}

    with pytest.raises(ValidationError, match="ALLOW_EPHEMERAL_STORAGE"):
        make_settings(**PRODUCTION, **database, **backends)

    allowed = make_settings(**PRODUCTION, **database, **backends, allow_ephemeral_storage=True)
    assert allowed.environment is Environment.PRODUCTION


def test_production_accepts_postgres_and_builds_without_a_database() -> None:
    # create_app is eager but never touches the network: the pool opens in the lifespan.
    app = create_app(make_settings(**PRODUCTION_POSTGRES), model_provider=FakeModelProvider())

    assert app.state.container.database is not None


def test_in_memory_backend_has_no_database_pool() -> None:
    app = create_app(make_settings(), model_provider=FakeModelProvider())

    assert app.state.container.database is None
