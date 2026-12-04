"""RAG service contract and stream events."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Protocol

from rag_harness_service.core.security.identity import Identity
from rag_harness_service.models.domain import RetrievedChunk
from rag_harness_service.schemas.rag import (
    CheckpointListResponse,
    QueryRequest,
    QueryResponse,
    ResumeRequest,
    RewindRequest,
)


@dataclass(frozen=True, slots=True)
class TokenEvent:
    event: ClassVar[str] = "token"
    text: str


@dataclass(frozen=True, slots=True)
class InterruptEvent:
    event: ClassVar[str] = "interrupt"
    thread_id: str
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class FinalEvent:
    event: ClassVar[str] = "final"
    response: QueryResponse


@dataclass(frozen=True, slots=True)
class ErrorEvent:
    event: ClassVar[str] = "error"
    code: str
    message: str


StreamEvent = TokenEvent | InterruptEvent | FinalEvent | ErrorEvent


class RagServiceProtocol(Protocol):
    async def query(
        self,
        identity: Identity,
        request: QueryRequest,
        *,
        origin: Literal["api", "eval"] = "api",
        force_hitl_disabled: bool = False,
    ) -> QueryResponse: ...

    async def open_stream(
        self, identity: Identity, request: QueryRequest
    ) -> AsyncIterator[StreamEvent]:
        """Validates EAGERLY (alias, skill, thread state) and raises ServiceError before any byte
        is sent; returns the event generator. Stream is tokens* then exactly one of
        interrupt|final|error."""

    async def resume(
        self, identity: Identity, thread_id: str, decision: ResumeRequest
    ) -> QueryResponse: ...

    async def rewind(
        self, identity: Identity, thread_id: str, request: RewindRequest
    ) -> QueryResponse: ...

    async def list_checkpoints(
        self, identity: Identity, thread_id: str
    ) -> CheckpointListResponse: ...

    async def retrieve_only(
        self, identity: Identity, question: str, *, top_k: int | None = None
    ) -> list[RetrievedChunk]: ...
