"""Deterministic fakes: no network, no AWS."""

import hashlib
import re
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import jwt
import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field

from rag_harness_service.core.config import AwsPartition, GatewayBackend, Settings
from rag_harness_service.core.exceptions import UnknownModelAliasError
from rag_harness_service.gateway.types import ModelKind, ModelRoute

TEST_JWT_SECRET = "test-only-secret-" + "x" * 40


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {"environment": "development", "jwt_secret": TEST_JWT_SECRET}
    values.update(overrides)
    return Settings(_env_file=None, **values)  # never read a developer's .env


def mint_token(
    *,
    tenant_id: str = "tenant-a",
    user_id: str = "user-1",
    clearance: str = "internal",
    roles: Sequence[str] = (),
    secret: str = TEST_JWT_SECRET,
    expires_in: int = 3600,
    **extra: Any,
) -> str:
    now = int(time.time())
    claims = {
        "sub": user_id,
        "tenant_id": tenant_id,
        "clearance": clearance,
        "roles": list(roles),
        "iat": now,
        "exp": now + expires_in,
        **extra,
    }
    return jwt.encode(claims, secret, algorithm="HS256")


def auth_header(**kwargs: Any) -> dict[str, str]:
    return {"Authorization": f"Bearer {mint_token(**kwargs)}"}


def _text(message: BaseMessage) -> str:
    content = message.content
    return (
        content
        if isinstance(content, str)
        else " ".join(b.get("text", "") for b in content if isinstance(b, dict))
    )


DOC_ID_ATTR = re.compile(r'doc_id="([^"]+)"')


def cite_retrieved_responder(messages: list[BaseMessage]) -> str:
    ids = DOC_ID_ATTR.findall(_text(messages[-1]))
    return f"Per the documents [{ids[0]}] this is the answer." if ids else "No documents."


class ScriptedChatModel(BaseChatModel):
    responder: Callable[[list[BaseMessage]], str] = cite_retrieved_responder
    fail_with: Exception | None = None
    calls: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def _respond(self, messages: list[BaseMessage]) -> str:
        self.calls.append(list(messages))
        if self.fail_with is not None:
            raise self.fail_with
        return self.responder(list(messages))

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self._respond(messages)))]
        )

    def _stream(
        self, messages, stop=None, run_manager=None, **kwargs
    ) -> Iterator[ChatGenerationChunk]:
        # Do NOT call run_manager.on_llm_new_token: BaseChatModel already does it per chunk.
        for piece in re.split(r"(\s+)", self._respond(messages)):
            if piece:
                yield ChatGenerationChunk(message=AIMessageChunk(content=piece))


class HashingEmbeddings(Embeddings):
    """Bag-of-words hashed with sha256 (NOT hash(): salted per process), L2-normalised.
    Shared tokens => higher cosine, so ranking/threshold tests are meaningful."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.query_calls = 0
        self.document_calls = 0

    def _vec(self, text: str) -> list[float]:
        v = np.zeros(self.dim)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            v[int.from_bytes(hashlib.sha256(tok.encode()).digest()[:4], "big") % self.dim] += 1.0
        n = np.linalg.norm(v)
        return (v / n if n else v).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls += 1
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return self._vec(text)


class FakeModelProvider:
    def __init__(
        self,
        *,
        chat: dict[str, BaseChatModel] | None = None,
        default_chat: BaseChatModel | None = None,
        embeddings: Embeddings | None = None,
        chat_aliases: Sequence[str] = ("fast", "smart", "judge"),
        embedding_aliases: Sequence[str] = ("embed",),
    ) -> None:
        self._chat = dict(chat or {})
        self._default = default_chat or ScriptedChatModel()
        self._embeddings = embeddings or HashingEmbeddings()
        self._kinds = {a: ModelKind.CHAT for a in chat_aliases} | {
            a: ModelKind.EMBEDDING for a in embedding_aliases
        }
        self.requested: list[tuple[str, float | None]] = []

    def resolve(self, alias: str, kind: ModelKind) -> ModelRoute:
        if self._kinds.get(alias) is not kind:
            raise UnknownModelAliasError(f"unknown {kind.value} alias", details={"alias": alias})
        return ModelRoute(
            alias=alias,
            kind=kind,
            model_id=f"fake/{alias}",
            backend=GatewayBackend.BEDROCK_DIRECT,
            partition=AwsPartition.COMMERCIAL,
        )

    def chat(self, alias: str, *, temperature: float = 0.0) -> BaseChatModel:
        self.resolve(alias, ModelKind.CHAT)
        self.requested.append((alias, temperature))
        return self._chat.get(alias, self._default)

    def embeddings(self, alias: str) -> Embeddings:
        self.resolve(alias, ModelKind.EMBEDDING)
        self.requested.append((alias, None))
        return self._embeddings
