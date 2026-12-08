"""Cached chat and embedding model factories behind the ModelProvider contract."""

from functools import lru_cache

from botocore.config import Config
from langchain_aws import BedrockEmbeddings, ChatBedrockConverse
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import SecretStr

from rag_harness_service.core.config import GatewayBackend, Settings
from rag_harness_service.core.exceptions import ConfigurationError
from rag_harness_service.gateway.router import ModelRouter
from rag_harness_service.gateway.types import ModelKind, ModelRoute

# langchain-openai refuses to build without a key; an unauthenticated LiteLLM proxy ignores it.
_UNAUTHENTICATED_PROXY_KEY = SecretStr("unused-unauthenticated-proxy")


def bedrock_client_config(settings: Settings) -> Config:
    """FIPS is enabled only through botocore endpoint resolution; no URL is hard-coded."""
    return Config(
        region_name=settings.effective_region,
        use_fips_endpoint=settings.use_fips,
        retries={"mode": "standard", "total_max_attempts": settings.model_max_attempts},
        connect_timeout=10,
        read_timeout=settings.model_timeout_seconds,
    )


class GatewayModelProvider:
    def __init__(self, settings: Settings, router: ModelRouter | None = None) -> None:
        self._settings = settings
        self._router = router or ModelRouter(settings)
        # Late-bound so tests (and subclasses) can replace _build_chat / _build_embeddings.
        self._chat_cached = lru_cache(maxsize=32)(
            lambda alias, temperature: self._build_chat(alias, temperature)
        )
        self._embed_cached = lru_cache(maxsize=32)(lambda alias: self._build_embeddings(alias))

    def resolve(self, alias: str, kind: ModelKind) -> ModelRoute:
        return self._router.resolve(alias, kind)

    def chat(self, alias: str, *, temperature: float = 0.0) -> BaseChatModel:
        # Resolve first: an unknown alias raises here and lru_cache never stores exceptions.
        self._router.resolve(alias, ModelKind.CHAT)
        return self._chat_cached(alias, round(temperature, 3))

    def embeddings(self, alias: str, *, dimensions: int | None = None) -> Embeddings:
        if dimensions is not None:  # never drop it silently: it is part of the stored identity
            raise ConfigurationError("EMBEDDING_DIMENSIONS is not supported by this provider")
        self._router.resolve(alias, ModelKind.EMBEDDING)
        return self._embed_cached(alias)

    def _build_chat(self, alias: str, temperature: float) -> BaseChatModel:
        route = self._router.resolve(alias, ModelKind.CHAT)
        settings = self._settings
        if route.backend is GatewayBackend.LITELLM:
            return ChatOpenAI(
                model=route.model_id,
                base_url=settings.litellm_base_url,
                api_key=settings.litellm_api_key or _UNAUTHENTICATED_PROXY_KEY,
                timeout=settings.model_timeout_seconds,
                max_retries=settings.model_max_attempts,
                temperature=temperature,
            )
        return ChatBedrockConverse(
            model=route.model_id,
            region_name=settings.effective_region,
            config=bedrock_client_config(settings),
            endpoint_url=settings.bedrock_endpoint_url,
            temperature=temperature,
        )

    def _build_embeddings(self, alias: str) -> Embeddings:
        route = self._router.resolve(alias, ModelKind.EMBEDDING)
        settings = self._settings
        if route.backend is GatewayBackend.LITELLM:
            return OpenAIEmbeddings(
                model=route.model_id,
                base_url=settings.litellm_base_url,
                api_key=settings.litellm_api_key or _UNAUTHENTICATED_PROXY_KEY,
                check_embedding_ctx_length=False,
            )
        return BedrockEmbeddings(
            model_id=route.model_id,
            region_name=settings.effective_region,
            config=bedrock_client_config(settings),
            endpoint_url=settings.bedrock_endpoint_url,
        )
