"""Deterministic fakes: no network, no model provider."""

import hashlib
import re
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import jwt
import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field

from rag_harness_service.core.config import Settings
from rag_harness_service.gateway.preflight import GatewayReport

TEST_JWT_SECRET = "test-only-secret-" + "x" * 40
# pydantic-settings treats `_secrets_dir=None` as "use the class default", so hermeticity (a
# RAG_SECRETS_DIR in the environment must not leak in) needs a real, empty directory.
_EMPTY_SECRETS_DIR = tempfile.TemporaryDirectory(prefix="rag-test-empty-secrets-")


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {"environment": "development", "jwt_secret": TEST_JWT_SECRET}
    values.update(overrides)
    # never read a developer's .env or a secrets directory
    return Settings(_env_file=None, _secrets_dir=_EMPTY_SECRETS_DIR.name, **values)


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
    model_name: str | None = None  # reported as response_metadata["model_name"] when set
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
        metadata = {"model_name": self.model_name} if self.model_name else {}
        message = AIMessage(content=self._respond(messages), response_metadata=metadata)
        return ChatResult(generations=[ChatGeneration(message=message)])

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
    """Serves any alias (the Gateway, not the provider, decides what exists). `verify` records the
    mapping it was given and raises `verify_error` when set; `events` records `verify` and
    `aclose` so tests can assert startup and shutdown order."""

    def __init__(
        self,
        *,
        chat: dict[str, BaseChatModel] | None = None,
        default_chat: BaseChatModel | None = None,
        embeddings: Embeddings | None = None,
        verify_error: Exception | None = None,
        events: list[str] | None = None,
    ) -> None:
        self._chat = dict(chat or {})
        self._default = default_chat or ScriptedChatModel()
        self._embeddings = embeddings or HashingEmbeddings()
        self.verify_error = verify_error
        self.events: list[str] = events if events is not None else []
        self.requested: list[tuple[str, float | None]] = []
        self.embedding_dimensions: list[int | None] = []
        self.verified: list[dict[str, str]] = []
        self.closed = False

    def chat(self, alias: str, *, temperature: float = 0.0) -> BaseChatModel:
        self.requested.append((alias, temperature))
        return self._chat.get(alias, self._default)

    def embeddings(self, alias: str, *, dimensions: int | None = None) -> Embeddings:
        self.requested.append((alias, None))
        self.embedding_dimensions.append(dimensions)
        return self._embeddings

    async def verify(self, required_aliases: Mapping[str, str]) -> GatewayReport:
        self.events.append("verify")
        self.verified.append(dict(required_aliases))
        if self.verify_error is not None:
            raise self.verify_error
        return GatewayReport(version="fake", aliases=tuple(sorted(set(required_aliases.values()))))

    async def aclose(self) -> None:
        self.events.append("aclose")
        self.closed = True


def pdf_with_text(text_stream: bytes) -> bytes:
    """A minimal valid one-page PDF whose content stream is `text_stream`."""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(text_stream) + text_stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return out
