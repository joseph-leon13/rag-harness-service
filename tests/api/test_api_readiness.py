"""/health is liveness (no database); /ready is readiness (the pool answers) and leaks nothing."""

import socket
from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient

from rag_harness_service.container import create_app
from rag_harness_service.repositories.postgres.database import PostgresDatabase
from tests.api.apihelpers import ApiRig
from tests.api.conftest import RigFactory
from tests.fakes import FakeModelProvider, make_settings
from tests.pgtest import PgUrls

READY_URL = "/api/v1/ready"
HEALTH_URL = "/api/v1/health"
NOT_READY_BODY = {
    "error": {"code": "SERVICE_UNAVAILABLE", "message": "service is not ready", "details": {}}
}


def postgres_overrides(urls: PgUrls) -> dict:
    return {
        "storage_backend": "postgres",
        "checkpointer": "postgres",
        "database_url": urls.app,
    }


async def test_memory_backend_is_ready_without_credentials(rig: ApiRig) -> None:
    response = await rig.client.get(READY_URL)

    assert (response.status_code, response.json()) == (200, {"status": "ready"})


@pytest.mark.postgres
async def test_postgres_is_ready_when_the_pool_answers(
    make_rig: RigFactory, pg_clean: PgUrls
) -> None:
    rig = await make_rig(**postgres_overrides(pg_clean))

    response = await rig.client.get(READY_URL)

    assert (response.status_code, response.json()) == (200, {"status": "ready"})


@pytest.mark.postgres
async def test_ready_is_503_with_no_detail_when_the_pool_is_closed_but_health_stays_up(
    make_rig: RigFactory, pg_clean: PgUrls
) -> None:
    rig = await make_rig(**postgres_overrides(pg_clean))
    await rig.container.database.close()

    ready = await rig.client.get(READY_URL)
    health = await rig.client.get(HEALTH_URL)

    assert ready.status_code == 503
    assert ready.json() == NOT_READY_BODY  # exact: no host, role, driver text, or exception
    assert (health.status_code, health.json()["status"]) == (200, "ok")


async def test_ready_is_503_with_the_same_bare_body_when_the_checkpointer_pool_is_down(
    rig: ApiRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def down(*, timeout_s: float = 2.0) -> bool:
        return False

    monkeypatch.setattr(rig.container.checkpointer_factory, "ping", down)

    response = await rig.client.get(READY_URL)

    assert response.status_code == 503
    assert response.json() == NOT_READY_BODY


def unused_local_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
async def unreachable_database_client() -> AsyncIterator[AsyncClient]:
    """An app whose database pool is open (min_size=0, so nothing connects) but every connection
    attempt is refused: the shape of 'the database went away after startup'."""
    port = unused_local_port()
    app = create_app(make_settings(), model_provider=FakeModelProvider())
    dead = PostgresDatabase(
        f"host=127.0.0.1 port={port} user=nobody dbname=ghost password=hunter2",
        min_size=0,
        max_size=1,
        timeout_s=1.0,
        name="rag-test-dead",
    )
    await dead.open()
    object.__setattr__(app.state.container, "database", dead)  # the container is frozen
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client
    await dead.close()


async def test_ready_is_503_with_no_detail_when_the_database_is_unreachable(
    unreachable_database_client: AsyncClient,
) -> None:
    response = await unreachable_database_client.get(READY_URL)

    assert response.status_code == 503
    assert response.json() == NOT_READY_BODY
    for leaked in ("127.0.0.1", "hunter2", "ghost", "nobody", "refused", "Pool"):
        assert leaked not in response.text


async def test_health_stays_up_when_the_database_is_unreachable(
    unreachable_database_client: AsyncClient,
) -> None:
    response = await unreachable_database_client.get(HEALTH_URL)

    assert response.status_code == 200
