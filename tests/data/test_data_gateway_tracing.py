"""M1: ambient LangSmith / LangChain tracing must never ship prompts to a third party.

With LANGSMITH_TRACING / LANGCHAIN_TRACING_V2 plus an endpoint and a key set, LangChain posts each
model call's prompt text (and the key) to that endpoint. The chokepoint is
core/tracing_guard.enforce_tracing_off (container build and provider construction): it refuses an
enabling environment and forces the library switches off. A REAL loopback capture server stands in
for the third party, so the proof is "zero connections", not a mock's say-so.
"""

import asyncio

import pytest

from rag_harness_service.container import build_container, create_app
from rag_harness_service.core import tracing_guard
from rag_harness_service.core.exceptions import ConfigurationError
from tests.fakes import FakeModelProvider, make_settings
from tests.gatewaymock import MockGateway, make_provider

PROMPT = "PROMPTSECRET-tenant-document-text"
KEY_CANARY = "lsv2_pt_ambient_canary_key"


class CaptureServer:
    """A loopback HTTP server that records every connection and answers 200 {}."""

    def __init__(self) -> None:
        self.connections = 0
        self.data = b""
        self.port = 0
        self._server: asyncio.AbstractServer | None = None

    async def _handle(self, reader, writer) -> None:
        self.connections += 1
        try:
            while chunk := await asyncio.wait_for(reader.read(65536), 0.5):
                self.data += chunk
                if b"\r\n\r\n" in self.data:
                    break
        except (TimeoutError, ConnectionError):
            pass
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
        try:
            await writer.drain()
        finally:
            writer.close()

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        assert self._server is not None
        self._server.close()
        await self._server.wait_closed()


@pytest.fixture
async def capture():
    server = CaptureServer()
    await server.start()
    yield server
    await server.stop()


@pytest.fixture(autouse=True)
def _fresh_langsmith_state():
    import langsmith
    from langsmith._internal import _context

    def reset() -> None:
        _context._GLOBAL_TRACING_ENABLED = None
        _context._TRACING_ENABLED.set(None)  # configure() also sets the context variable
        langsmith.utils.get_env_var.cache_clear()

    reset()
    yield
    reset()


def set_ambient_tracing(monkeypatch, port: int) -> None:
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.setenv(name, "true")
    for name in ("LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{port}")
    monkeypatch.setenv("LANGSMITH_API_KEY", KEY_CANARY)


async def exercise(provider) -> None:
    """One chat, one stream and an embedding call, then drain LangChain's background tracers."""
    from langchain_core.tracers.langchain import wait_for_all_tracers

    await provider.chat("fast").ainvoke(PROMPT)
    _ = [chunk async for chunk in provider.chat("fast").astream(PROMPT)]
    await provider.embeddings("embed").aembed_documents([PROMPT])
    await asyncio.to_thread(wait_for_all_tracers)


# ---- the refusal ----------------------------------------------------------------------------


def test_the_tracing_flag_tuple_is_pinned_literally():
    # Every other test iterates TRACING_FLAGS, so deleting a flag from the constant would shrink
    # the tests and the guard together and still pass. Adding a flag means editing this list too.
    assert tracing_guard.TRACING_FLAGS == (
        "LANGSMITH_TRACING",
        "LANGSMITH_TRACING_V2",
        "LANGCHAIN_TRACING_V2",
        "LANGCHAIN_TRACING",
        "LANGCHAIN_HANDLER",
        "LANGSMITH_OTEL_ENABLED",
    )


@pytest.mark.parametrize("flag", tracing_guard.TRACING_FLAGS)
@pytest.mark.parametrize("value", ["true", "TRUE", "1", "yes", "on", "local", " true "])
def test_an_enabling_tracing_flag_refuses_the_provider_and_the_app(monkeypatch, flag, value):
    monkeypatch.setenv(flag, value)

    with pytest.raises(ConfigurationError) as raised:
        make_provider(MockGateway())
    with pytest.raises(ConfigurationError):
        build_container(make_settings(), model_provider=FakeModelProvider())
    with pytest.raises(ConfigurationError):
        create_app(make_settings(), model_provider=FakeModelProvider())

    assert f"environment ({flag})" in raised.value.message  # the name, and only the name


@pytest.mark.parametrize("value", ["", "false", "FALSE", "0", "no", "off", " false "])
def test_an_explicit_off_value_is_accepted(monkeypatch, value):
    for flag in tracing_guard.TRACING_FLAGS:
        monkeypatch.setenv(flag, value)

    make_provider(MockGateway())
    build_container(make_settings(), model_provider=FakeModelProvider())


def test_the_refusal_names_every_enabling_flag_and_never_a_key(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", KEY_CANARY)

    with pytest.raises(ConfigurationError) as raised:
        make_provider(MockGateway())

    text = raised.value.message + repr(raised.value)
    assert "LANGSMITH_TRACING" in text and "LANGCHAIN_TRACING_V2" in text
    assert KEY_CANARY not in text


async def test_the_refusal_fires_before_any_connection_to_the_tracing_endpoint(
    monkeypatch, capture
):
    set_ambient_tracing(monkeypatch, capture.port)

    with pytest.raises(ConfigurationError):
        make_provider(MockGateway())
    await asyncio.sleep(0.2)

    assert capture.connections == 0


# ---- the off-switch (refusal bypassed, so only the switch stands in the way) ----------------


async def test_with_the_refusal_bypassed_the_off_switch_still_sends_nothing(monkeypatch, capture):
    monkeypatch.setattr(tracing_guard, "refuse_ambient_tracing", lambda environ=None: None)
    set_ambient_tracing(monkeypatch, capture.port)
    provider = make_provider(MockGateway())

    await exercise(provider)

    assert capture.connections == 0 and PROMPT.encode() not in capture.data
    assert KEY_CANARY.encode() not in capture.data


async def test_the_off_switch_holds_when_a_flag_is_set_after_startup(monkeypatch, capture):
    provider = make_provider(MockGateway())  # startup path ran with a clean environment
    set_ambient_tracing(monkeypatch, capture.port)

    await exercise(provider)

    assert capture.connections == 0 and PROMPT.encode() not in capture.data


async def test_positive_control_without_the_guard_the_prompt_does_reach_the_endpoint(
    monkeypatch, capture
):
    # Proves the capture server and the scenario can see a leak at all.
    monkeypatch.setattr(tracing_guard, "refuse_ambient_tracing", lambda environ=None: None)
    monkeypatch.setattr(tracing_guard, "force_tracing_off", lambda: None)
    set_ambient_tracing(monkeypatch, capture.port)
    provider = make_provider(MockGateway())

    await exercise(provider)
    await asyncio.sleep(0.5)

    assert capture.connections > 0
    assert PROMPT.encode() in capture.data or KEY_CANARY.encode() in capture.data


def test_the_image_defaults_tracing_off():
    from pathlib import Path

    dockerfile = (Path(__file__).resolve().parents[2] / "Dockerfile").read_text(encoding="utf-8")

    assert "LANGSMITH_TRACING=false" in dockerfile and "LANGCHAIN_TRACING_V2=false" in dockerfile


# ---- each half of the off-switch holds on its own -------------------------------------------


def _tracing_is_on() -> bool:
    from langsmith import utils

    utils.get_env_var.cache_clear()
    return bool(utils.tracing_is_enabled())


def test_the_forced_environment_flags_alone_keep_tracing_off(monkeypatch):
    import langsmith

    monkeypatch.setattr(langsmith, "configure", lambda **kwargs: None)  # the global switch is out
    tracing_guard.force_tracing_off()

    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.setenv(name, "true")  # set later by someone, V2 of LANGSMITH stays forced false

    assert _tracing_is_on() is False


def test_the_global_switch_alone_keeps_tracing_off(monkeypatch):
    tracing_guard.force_tracing_off()
    for name in tracing_guard.TRACING_FLAGS:
        monkeypatch.setenv(name, "true")  # every flag now says on, as if set after startup

    assert _tracing_is_on() is False


def test_without_the_off_switch_those_flags_would_turn_tracing_on(monkeypatch):
    for name in tracing_guard.TRACING_FLAGS:
        monkeypatch.setenv(name, "true")

    assert _tracing_is_on() is True  # sensitivity of the two tests above
