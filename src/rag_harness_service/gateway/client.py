"""The ONE model-client chokepoint: GatewayModelProvider.

Every chat and embedding model the service uses is built here, against exactly one upstream
(GATEWAY_BASE_URL) with exactly one credential (GATEWAY_API_KEY, a scoped virtual key). This is the
only module that imports `openai` and `langchain_openai`.

Why every line of the constructors is explicit (ADR 0002):
- `base_url`, `api_key`, `organization=None`, `openai_proxy=None` and `output_version=None`: the
  SDKs read OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_ORG_ID, OPENAI_PROXY, LC_OUTPUT_VERSION and
  more from the environment when a value is not given. Explicit values mean the environment cannot
  redirect or re-authenticate traffic. The SDKs still fall back to OPENAI_ORG_ID / OPENAI_PROJECT_ID
  for a header even when the argument is None, so the request hook removes those two headers.
- HTTP clients are built from the SDK's own classes with `trust_env=False` (no ambient proxies)
  and `follow_redirects=False` (the key never follows a redirect off the Gateway), and carry the
  correlation hooks (trace id out, call id logged).
- `max_retries = MODEL_MAX_ATTEMPTS - 1`: the SDK is the ONE retry layer (the Gateway has none).
- `use_responses_api=False`: no alias may steer ChatOpenAI to /v1/responses by looking like an
  OpenAI model name.
- Embeddings send raw strings (`check_embedding_ctx_length=False`) and `encoding_format=float`.
"""

from collections.abc import Awaitable, Callable, Mapping
from functools import lru_cache
from typing import Any

import httpx
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from openai import DefaultAsyncHttpxClient, DefaultHttpxClient
from opentelemetry.instrumentation.httpx import HTTPX2ClientInstrumentor
from pydantic import SecretStr

from rag_harness_service.core.config import Settings
from rag_harness_service.core.exceptions import ConfigurationError
from rag_harness_service.core.telemetry import Telemetry
from rag_harness_service.core.tracing_guard import enforce_tracing_off
from rag_harness_service.gateway.hooks import (
    make_async_request_hook,
    make_async_response_hook,
    make_request_hook,
    make_response_hook,
)
from rag_harness_service.gateway.preflight import GatewayReport, verify_gateway

# Only GatewayModelProvider is public: tests/modelpathgate.py asserts this `__all__` and that only
# container.py imports the class (nothing may reach the SDK modules through this module).
__all__ = ["GatewayModelProvider"]

# Headers the SDK adds from OPENAI_ORG_ID / OPENAI_PROJECT_ID even when the argument is None. A
# Gateway key has no organisation; an ambient value must never reach the wire.
_AMBIENT_HEADERS = ("openai-organization", "openai-project")
_CHAT_CACHE_SIZE = 32
_EMBEDDINGS_CACHE_SIZE = 8


def _strip_ambient_headers(request: Any) -> None:
    for name in _AMBIENT_HEADERS:
        if name in request.headers:
            del request.headers[name]


async def _strip_ambient_headers_async(request: Any) -> None:
    _strip_ambient_headers(request)


def _sync_hooks() -> dict[str, list[Callable[[Any], Any]]]:
    return {
        "request": [_strip_ambient_headers, make_request_hook()],
        "response": [make_response_hook()],
    }


def _async_hooks() -> dict[str, list[Callable[[Any], Awaitable[None]]]]:
    return {
        "request": [_strip_ambient_headers_async, make_async_request_hook()],
        "response": [make_async_response_hook()],
    }


class GatewayModelProvider:
    """`transport` is a test hook for the SDK's HTTP clients (an httpx2-compatible transport: the
    SDK is backed by httpx2); `verify_transport` is the same for `verify` (an httpx transport)."""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: Any | None = None,
        verify_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        enforce_tracing_off()  # before any client exists: no prompt leaves through a tracer
        base_url, api_key = settings.gateway_base_url, settings.gateway_api_key
        if not base_url or api_key is None:
            raise ConfigurationError(
                "GATEWAY_BASE_URL and GATEWAY_API_KEY are required: every model call goes "
                "through the Gateway."
            )
        self._settings = settings
        self._base_url: str = base_url
        self._api_key: SecretStr = api_key
        self._verify_transport = verify_transport
        # Late-bound so tests can count builds. lru_cache never stores an exception.
        self._chat_cached = lru_cache(maxsize=_CHAT_CACHE_SIZE)(
            lambda alias, temperature: self._build_chat(alias, temperature)
        )
        self._embed_cached = lru_cache(maxsize=_EMBEDDINGS_CACHE_SIZE)(
            lambda alias, dimensions: self._build_embeddings(alias, dimensions)
        )
        client_args: dict[str, Any] = {"trust_env": False, "follow_redirects": False}
        if transport is not None:
            client_args["transport"] = transport
        self._http_client = DefaultHttpxClient(event_hooks=_sync_hooks(), **client_args)
        self._http_async_client = DefaultAsyncHttpxClient(event_hooks=_async_hooks(), **client_args)

    # ------------------------------------------------------------------ the ModelProvider contract

    def chat(self, alias: str, *, temperature: float = 0.0) -> BaseChatModel:
        return self._chat_cached(alias, round(temperature, 3))

    def embeddings(self, alias: str, *, dimensions: int | None = None) -> Embeddings:
        return self._embed_cached(alias, dimensions)

    async def verify(self, required_aliases: Mapping[str, str]) -> GatewayReport:
        return await verify_gateway(
            self._base_url,
            self._api_key.get_secret_value(),
            required_aliases,
            transport=self._verify_transport,
        )

    def instrument_http(self, telemetry: Telemetry) -> None:
        """Trace every model HTTP call (one client span each, W3C `traceparent` sent to the
        Gateway so its spans join the trace). The SDK runs on httpx2, so the httpx2 instrumentor
        is applied to these two clients directly; it records method, URL, status and duration,
        never a body, and headers only if the environment asks (refused by the tracing guard)."""
        for client in (self._http_client, self._http_async_client):
            HTTPX2ClientInstrumentor.instrument_client(
                client,
                tracer_provider=telemetry.tracer_provider,
                meter_provider=telemetry.meter_provider,
            )

    async def aclose(self) -> None:
        """Closes the HTTP clients. Idempotent; call after every user of a model is done."""
        await self._http_async_client.aclose()
        self._http_client.close()

    # ------------------------------------------------------------------ construction

    def _build_chat(self, alias: str, temperature: float) -> BaseChatModel:
        settings = self._settings
        return ChatOpenAI(
            model=alias,
            base_url=self._base_url,
            api_key=self._api_key,
            organization=None,
            openai_proxy=None,
            use_responses_api=False,
            output_version=None,
            http_socket_options=(),
            timeout=settings.model_timeout_seconds,
            max_retries=settings.model_max_attempts - 1,
            temperature=temperature,
            http_client=self._http_client,
            http_async_client=self._http_async_client,
        )

    def _build_embeddings(self, alias: str, dimensions: int | None) -> Embeddings:
        settings = self._settings
        return OpenAIEmbeddings(
            model=alias,
            base_url=self._base_url,
            api_key=self._api_key,
            organization=None,
            openai_proxy=None,
            check_embedding_ctx_length=False,
            dimensions=dimensions,
            model_kwargs={"encoding_format": "float"},
            timeout=settings.model_timeout_seconds,
            max_retries=settings.model_max_attempts - 1,
            http_client=self._http_client,
            http_async_client=self._http_async_client,
        )
