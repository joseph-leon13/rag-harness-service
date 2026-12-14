"""Startup wiring of the Gateway: V10 (verify aborts the lifespan), V11 (no Gateway, no app), V12
(shutdown order). A fake provider scripts the failures; the real one is used where it matters.
"""

import asyncio
import importlib
import sys

import pytest

from rag_harness_service.container import build_container, create_app
from rag_harness_service.core.exceptions import ConfigurationError, ServiceUnavailableError
from rag_harness_service.core.security.identity import Classification, Identity
from tests.fakes import FakeModelProvider, HashingEmbeddings, make_settings
from tests.gatewaymock import MockGateway, Reply, make_provider


async def run_lifespan(app) -> None:
    async with app.router.lifespan_context(app):
        pass


# ---- V10 ----------------------------------------------------------------------------------


async def test_v10_with_a_healthy_provider_the_app_starts_and_verify_got_the_named_aliases():
    provider = FakeModelProvider()
    settings = make_settings(eval_judge_alias="judge", chat_aliases_allowed=("extra",))
    app = create_app(settings, model_provider=provider)

    await run_lifespan(app)

    assert provider.verified == [dict(settings.required_aliases)]
    assert provider.verified[0]["EMBEDDING_ALIAS"] == "embed"


@pytest.mark.parametrize(
    "failure",
    [
        ConfigurationError("The Gateway has no database"),
        ServiceUnavailableError("The model Gateway is unavailable (readiness: timeout)."),
    ],
)
async def test_v10_a_provider_whose_verify_raises_aborts_the_lifespan(failure):
    provider = FakeModelProvider(verify_error=failure)
    app = create_app(make_settings(), model_provider=provider)

    with pytest.raises(type(failure)) as raised:
        await run_lifespan(app)

    assert raised.value is failure
    assert provider.closed  # a refused start still releases the provider


async def test_v10_the_app_serves_nothing_when_verify_fails():
    app = create_app(
        make_settings(), model_provider=FakeModelProvider(verify_error=ConfigurationError("x"))
    )

    with pytest.raises(ConfigurationError):
        await run_lifespan(app)

    assert not hasattr(app.state, "rag")  # the graph and services were never built


async def test_v10_the_real_provider_refuses_to_start_when_the_gateway_has_no_database():
    gateway = MockGateway()
    gateway.script(
        "/health/readiness",
        Reply(json={"status": "healthy", "db": "Not connected", "litellm_version": "1.112.3"}),
    )
    app = create_app(make_settings(), model_provider=make_provider(gateway))

    with pytest.raises(ConfigurationError, match="no database; virtual keys need one"):
        await run_lifespan(app)


# ---- V11 ----------------------------------------------------------------------------------


@pytest.mark.parametrize("environment", ["development", "production"])
def test_v11_no_gateway_settings_means_no_app_in_every_environment(environment):
    settings = make_settings(
        environment=environment, jwt_secret="k" * 40, allow_ephemeral_storage=True
    )

    with pytest.raises(ConfigurationError, match="GATEWAY_BASE_URL and GATEWAY_API_KEY"):
        create_app(settings)
    with pytest.raises(ConfigurationError, match="GATEWAY_BASE_URL and GATEWAY_API_KEY"):
        build_container(settings)


def test_v11_the_entry_point_module_cannot_even_import_without_a_gateway(monkeypatch):
    # main.py builds the app at import, so "refuses to start without the Gateway" holds for
    # `uvicorn rag_harness_service.main:app` too (settings come from a hermetic make_settings).
    monkeypatch.setattr("rag_harness_service.container.get_settings", lambda: make_settings())
    monkeypatch.delitem(sys.modules, "rag_harness_service.main", raising=False)

    with pytest.raises(ConfigurationError, match="GATEWAY_BASE_URL"):
        importlib.import_module("rag_harness_service.main")

    assert "rag_harness_service.main" not in sys.modules


def test_v11_a_provider_given_explicitly_needs_no_gateway_settings():
    app = create_app(make_settings(), model_provider=FakeModelProvider())

    assert app.state.container.models is not None


# ---- V12 ----------------------------------------------------------------------------------


class SlowEmbeddings(HashingEmbeddings):
    def __init__(self, events: list[str]) -> None:
        super().__init__()
        self.events = events
        self.started = asyncio.Event()

    async def aembed_documents(self, texts):
        self.events.append("embedding-started")
        self.started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            self.events.append("embedding-cancelled")
            raise
        return await super().aembed_documents(texts)


async def test_v12_the_provider_is_closed_after_ingestion_is_drained():
    events: list[str] = []
    embeddings = SlowEmbeddings(events)
    provider = FakeModelProvider(embeddings=embeddings, events=events)
    app = create_app(make_settings(), model_provider=provider)
    container = app.state.container
    real_aclose = container.ingestion.aclose

    async def recording_aclose():
        events.append("ingestion.aclose")
        await real_aclose()

    container.ingestion.aclose = recording_aclose  # the instance, not the class

    async with app.router.lifespan_context(app):
        identity = Identity(tenant_id="t", user_id="u", clearance=Classification.INTERNAL)
        job = await container.ingestion.submit(
            identity,
            filename="a.txt",
            content=b"some text to embed",
            classification=Classification.PUBLIC,
        )
        await asyncio.wait_for(embeddings.started.wait(), 5)

    assert events == [
        "verify",
        "embedding-started",
        "ingestion.aclose",
        "embedding-cancelled",
        "aclose",
    ]
    # Shutdown leaves the job for recovery instead of failing it.
    assert (await container.jobs.get("t", job.job_id)).status.value in {"queued", "running"}


async def test_v12_the_real_provider_closes_its_http_clients_on_shutdown():
    provider = make_provider(MockGateway())
    app = create_app(make_settings(), model_provider=provider)

    async with app.router.lifespan_context(app):
        assert not provider._http_async_client.is_closed

    assert provider._http_async_client.is_closed and provider._http_client.is_closed


# ---- verify runs AFTER the database check ---------------------------------------------------


def _postgres_checkpointer_settings():
    return make_settings(
        checkpointer="postgres",
        database_url="postgresql://rag_app@db.invalid:5432/rag",
        database_password="pw",
    )


async def test_verify_runs_after_the_database_check(monkeypatch):
    events: list[str] = []
    provider = FakeModelProvider(events=events, verify_error=ConfigurationError("stop here"))

    async def database_check(settings):
        events.append("database")

    monkeypatch.setattr(
        "rag_harness_service.container.verify_database_from_settings", database_check
    )
    app = create_app(_postgres_checkpointer_settings(), model_provider=provider)

    with pytest.raises(ConfigurationError, match="stop here"):
        await run_lifespan(app)

    assert events == ["database", "verify", "aclose"]


async def test_a_failed_database_check_means_the_gateway_is_never_asked(monkeypatch):
    events: list[str] = []
    provider = FakeModelProvider(events=events)

    async def database_check(settings):
        raise ConfigurationError("database refused")

    monkeypatch.setattr(
        "rag_harness_service.container.verify_database_from_settings", database_check
    )
    app = create_app(_postgres_checkpointer_settings(), model_provider=provider)

    with pytest.raises(ConfigurationError, match="database refused"):
        await run_lifespan(app)

    assert "verify" not in events and provider.verified == []
