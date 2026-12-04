"""Repository contracts. Every method is async and takes tenant_id explicitly."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager

from langgraph.checkpoint.base import BaseCheckpointSaver

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import (
    ChunkRecord,
    Episode,
    EvalExample,
    FeedbackCandidateState,
    FeedbackRecord,
    IngestJob,
    JobStatus,
    SearchHit,
    TraceRecord,
)


class VectorRepository(ABC):
    @abstractmethod
    async def upsert_document(
        self,
        tenant_id: str,
        doc_id: str,
        chunks: Sequence[ChunkRecord],
        *,
        guard: Callable[[Classification | None], None] | None = None,
    ) -> int:
        """Atomically replace ALL chunks of (tenant_id, doc_id). ValueError if any chunk's
        tenant_id/doc_id differs from the arguments. Returns chunks written.

        guard, if given, is called under the write lock with the existing document's
        classification (None if absent) BEFORE anything is replaced; whatever it raises
        propagates and the existing chunks stay untouched."""

    @abstractmethod
    async def get_document_classification(
        self, tenant_id: str, doc_id: str
    ) -> Classification | None:
        """Highest classification among the document's chunks, or None if it does not exist."""

    @abstractmethod
    async def delete_document(self, tenant_id: str, doc_id: str) -> int: ...

    @abstractmethod
    async def search(
        self,
        tenant_id: str,
        query_embedding: Sequence[float],
        *,
        allowed_classifications: frozenset[Classification],
        top_k: int,
    ) -> list[SearchHit]:
        """Filter by tenant AND classification FIRST, then rank by cosine score descending
        (ties: chunk_id ascending). Never sort on documents/records."""

    @abstractmethod
    async def count(self, tenant_id: str) -> int: ...


class JobRepository(ABC):
    @abstractmethod
    async def create(self, job: IngestJob) -> None: ...

    @abstractmethod
    async def get(self, tenant_id: str, job_id: str) -> IngestJob | None: ...

    @abstractmethod
    async def update(
        self,
        tenant_id: str,
        job_id: str,
        *,
        status: JobStatus,
        error: str | None = None,
        chunk_count: int | None = None,
    ) -> IngestJob: ...


class TraceRepository(ABC):
    @abstractmethod
    async def save(self, record: TraceRecord) -> None: ...  # idempotent on (tenant_id, trace_id)

    @abstractmethod
    async def get(self, tenant_id: str, trace_id: str) -> TraceRecord | None: ...

    @abstractmethod
    async def list_for_thread(self, tenant_id: str, thread_id: str) -> list[TraceRecord]: ...


class FeedbackRepository(ABC):
    @abstractmethod
    async def add(self, record: FeedbackRecord) -> None: ...

    @abstractmethod
    async def list_for_tenant(
        self, tenant_id: str, *, candidate_state: FeedbackCandidateState | None = None
    ) -> list[FeedbackRecord]: ...


class EvalDatasetRepository(ABC):
    """Phase 1 has NO production caller of add(); phase 2's human review step is the only writer."""

    @abstractmethod
    async def list_for_tenant(self, tenant_id: str) -> list[EvalExample]: ...

    @abstractmethod
    async def add(self, example: EvalExample) -> None: ...


class EpisodicMemoryRepository(ABC):
    @abstractmethod
    async def record(self, episode: Episode) -> None: ...

    @abstractmethod
    async def recent(self, tenant_id: str, user_id: str, *, limit: int = 5) -> list[Episode]: ...


class CheckpointerFactory(ABC):
    @abstractmethod
    def open(self) -> AbstractAsyncContextManager[BaseCheckpointSaver]:
        """Yield a ready saver for the app lifetime. Memory now; phase 2 wraps
        AsyncPostgresSaver.from_conn_string(...) + await saver.setup()."""
