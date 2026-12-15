"""API test rig: the real app (real auth, repositories, graph) over fake models, in-process.

ASGITransport does not run the lifespan, so every client is created inside
`app.router.lifespan_context(app)`.
"""

from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from tests.api.apihelpers import ApiRig
from tests.fakes import FakeModelProvider, ScriptedChatModel, make_settings

RigFactory = Callable[..., Awaitable[ApiRig]]


@pytest.fixture
async def make_rig() -> AsyncIterator[RigFactory]:
    """Factory so a test can choose settings and models; everything is torn down afterwards."""
    stack: list[Any] = []

    async def factory(
        *,
        chat: ScriptedChatModel | None = None,
        models: FakeModelProvider | None = None,
        raise_app_exceptions: bool = True,
        telemetry: Any = None,
        **settings_overrides: Any,
    ) -> ApiRig:
        # Imported here so collecting a pure test (eval metrics) never loads the whole app.
        from rag_harness_service.container import create_app

        default_chat = chat or ScriptedChatModel()
        provider = models or FakeModelProvider(default_chat=default_chat)
        app = create_app(
            make_settings(**settings_overrides), model_provider=provider, telemetry=telemetry
        )
        lifespan = app.router.lifespan_context(app)
        await lifespan.__aenter__()
        client = AsyncClient(
            transport=ASGITransport(app=app, raise_app_exceptions=raise_app_exceptions),
            base_url="http://test",
        )
        stack.append((lifespan, client))
        return ApiRig(app=app, client=client, models=provider, chat=default_chat)

    yield factory
    for lifespan, client in reversed(stack):
        await client.aclose()
        await lifespan.__aexit__(None, None, None)


@pytest.fixture
async def rig(make_rig: RigFactory) -> ApiRig:
    return await make_rig()
