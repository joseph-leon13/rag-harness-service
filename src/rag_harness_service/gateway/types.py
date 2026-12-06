"""Model gateway contract."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from rag_harness_service.core.config import AwsPartition, GatewayBackend


class ModelKind(StrEnum):
    CHAT = "chat"
    EMBEDDING = "embedding"


@dataclass(frozen=True, slots=True)
class ModelRoute:
    alias: str
    kind: ModelKind
    model_id: str
    backend: GatewayBackend
    partition: AwsPartition
    base_url: str | None = None  # per-alias OpenAI-compatible endpoint (litellm backend)
    query_prefix: str = ""  # e.g. Qwen3: "Instruct: <task>\nQuery:"
    document_prefix: str = ""  # e.g. e5: "passage: "
    dimensions: int | None = None  # MRL output size, sent as `dimensions`


class ModelProvider(Protocol):
    def resolve(self, alias: str, kind: ModelKind) -> ModelRoute: ...  # UnknownModelAliasError
    def chat(self, alias: str, *, temperature: float = 0.0) -> BaseChatModel: ...
    def embeddings(self, alias: str) -> Embeddings: ...
