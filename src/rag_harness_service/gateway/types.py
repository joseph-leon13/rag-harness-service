"""Model gateway contract: what the rest of the service may ask of the model path."""

from collections.abc import Mapping
from typing import Protocol

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from rag_harness_service.gateway.preflight import GatewayReport


class ModelProvider(Protocol):
    """The only door to a model. The kind of an alias is the role it is configured for (a setting
    name); the Gateway enforces it per alias, so nothing here carries a catalog or a kind."""

    def chat(self, alias: str, *, temperature: float = 0.0) -> BaseChatModel: ...
    def embeddings(self, alias: str, *, dimensions: int | None = None) -> Embeddings: ...

    async def verify(self, required_aliases: Mapping[str, str]) -> GatewayReport:
        """Startup check ({setting name: alias}); raises ConfigurationError or
        ServiceUnavailableError. Never retries."""
        ...

    async def aclose(self) -> None: ...
