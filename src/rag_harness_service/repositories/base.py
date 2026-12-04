"""Repository contracts. Every method is async and takes tenant_id explicitly, except methods
whose name says they are cross-tenant maintenance (never reachable from a request)."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from typing import Final

from langgraph.checkpoint.base import BaseCheckpointSaver

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.core.text import NulRejectingRepository
from rag_harness_service.models.domain import (
    ChunkRecord,
    DocumentInfo,
    Episode,
    EvalExample,
    FeedbackCandidateState,
    FeedbackRecord,
    IngestJob,
    JobStatus,
    SearchHit,
    TraceRecord,
)

# The sweep's text and lease floor are fixed in the repository (and in SQL migration 0002): the
# sweep is the one cross-tenant write, so a caller can choose neither the message nor a tiny lease.
INGEST_INTERRUPTED_ERROR: Final = (
    "INGEST_INTERRUPTED: the service stopped before this job finished; submit the document again"
)
MIN_STALE_LEASE_SECONDS: Final = 30.0

DocumentGuard = Callable[[DocumentInfo | None], None]
MutationGuard = Callable[[DocumentInfo], None]


class VectorRepository(NulRejectingRepository, ABC):
    @abstractmethod
    async def upsert_document(
        self,
        tenant_id: str,
        doc_id: str,
        chunks: Sequence[ChunkRecord],
        *,
        owner_user_id: str,
        source_name: str,
        guard: DocumentGuard | None = None,
    ) -> int:
        """Atomically replace ALL chunks of (tenant_id, doc_id); returns chunks written.
        ValueError, nothing written, if: chunks is empty; a chunk's tenant_id/doc_id differs from
        the arguments; chunk_ids repeat; chunks disagree on classification, embedding_model or
        len(embedding); embedding_model is empty; the dimension is not 1..16000.
        A new document is owned by owner_user_id; a replacement keeps owner and created_at.
        guard runs under the per-(tenant, doc_id) write lock with the existing DocumentInfo (None if
        absent) BEFORE anything changes; whatever it raises propagates and nothing changes."""

    @abstractmethod
    async def get_document(self, tenant_id: str, doc_id: str) -> DocumentInfo | None: ...

    async def get_document_classification(
        self, tenant_id: str, doc_id: str
    ) -> Classification | None:
        info = await self.get_document(tenant_id, doc_id)
        return None if info is None else info.classification

    @abstractmethod
    async def delete_document(
        self, tenant_id: str, doc_id: str, *, guard: MutationGuard | None = None
    ) -> int:
        """Delete the document and all its chunks; returns chunks removed. Absent: 0 and guard is
        NOT called. guard runs under the same lock; if it raises nothing is deleted."""

    @abstractmethod
    async def reclassify_document(
        self,
        tenant_id: str,
        doc_id: str,
        classification: Classification,
        *,
        guard: MutationGuard | None = None,
    ) -> DocumentInfo | None:
        """Atomically set the classification of the document (and so of every chunk as search sees
        it). Absent: None, guard not called. Returns the updated DocumentInfo."""

    @abstractmethod
    async def search(
        self,
        tenant_id: str,
        query_embedding: Sequence[float],
        *,
        embedding_model: str,
        allowed_classifications: frozenset[Classification],
        top_k: int,
    ) -> list[SearchHit]:
        """Filter by tenant AND document classification AND (embedding_model,
        len(query_embedding)) FIRST, then rank by cosine score descending, ties by chunk_id
        ascending (codepoint order). EXACT: never an approximate index. A zero-norm query or chunk
        scores 0.0. top_k <= 0 returns []. Hit chunks carry the document's CURRENT
        classification."""

    @abstractmethod
    async def count_stale_embeddings(
        self,
        tenant_id: str,
        *,
        embedding_model: str,
        embedding_dim: int,
        allowed_classifications: frozenset[Classification],
    ) -> int:
        """Chunks in READABLE documents embedded with another model or dimension (so invisible to
        search). Never counts unreadable documents: no existence oracle."""

    @abstractmethod
    async def count(self, tenant_id: str) -> int: ...


class JobRepository(NulRejectingRepository, ABC):
    @abstractmethod
    async def create(self, job: IngestJob, *, max_active_per_tenant: int | None = None) -> None:
        """ValueError if (tenant_id, job_id) exists. With max_active_per_tenant, ATOMICALLY refuse
        with IngestCapacityError when the tenant already has that many queued+running jobs."""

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
    ) -> IngestJob:
        """JobNotFoundError if absent. error is overwritten (None clears it); chunk_count is kept
        when None; updated_at is refreshed; the lease is refreshed."""

    @abstractmethod
    async def count_active(self, tenant_id: str) -> int: ...

    @abstractmethod
    async def heartbeat(self, keys: Sequence[tuple[str, str]]) -> int:
        """Refresh the lease of these (tenant_id, job_id) if still queued/running; returns count."""

    @abstractmethod
    async def fail_stale(self, *, lease_seconds: float) -> int:
        """CROSS-TENANT maintenance: every queued/running job whose lease is at least
        max(lease_seconds, MIN_STALE_LEASE_SECONDS) old becomes failed with the fixed
        INGEST_INTERRUPTED_ERROR text. Returns the number failed. Never request-reachable."""


class TraceRepository(NulRejectingRepository, ABC):
    @abstractmethod
    async def save(self, record: TraceRecord) -> None: ...  # idempotent on (tenant_id, trace_id)

    @abstractmethod
    async def get(self, tenant_id: str, trace_id: str) -> TraceRecord | None: ...

    @abstractmethod
    async def list_for_thread(self, tenant_id: str, thread_id: str) -> list[TraceRecord]: ...


class FeedbackRepository(NulRejectingRepository, ABC):
    @abstractmethod
    async def add(self, record: FeedbackRecord) -> None:
        """ValueError on duplicate (tenant_id, feedback_id)."""

    @abstractmethod
    async def get(self, tenant_id: str, feedback_id: str) -> FeedbackRecord | None: ...

    @abstractmethod
    async def list_for_tenant(
        self, tenant_id: str, *, candidate_state: FeedbackCandidateState | None = None
    ) -> list[FeedbackRecord]:
        """Insertion order."""

    @abstractmethod
    async def resolve_candidate(
        self,
        tenant_id: str,
        feedback_id: str,
        *,
        decision: FeedbackCandidateState,
        reviewer_id: str,
        example: EvalExample | None,
    ) -> FeedbackRecord:
        """Compare-and-set PENDING_REVIEW -> decision (APPROVED or REJECTED), recording reviewer and
        time; iff APPROVED, insert `example` into the eval dataset in the SAME transaction.
        FeedbackNotFoundError if absent; CandidateNotPendingError if not pending (two concurrent
        reviews: exactly one wins). ValueError: decision not APPROVED/REJECTED; APPROVED without
        example or REJECTED with one; example.tenant_id != tenant_id or
        example.source_feedback_id != feedback_id. This is the ONLY production write path into
        the eval dataset."""


class EvalDatasetRepository(NulRejectingRepository, ABC):
    """list_for_tenant: insertion order. add: ValueError on duplicate (tenant_id, example_id)."""

    @abstractmethod
    async def list_for_tenant(self, tenant_id: str) -> list[EvalExample]: ...

    @abstractmethod
    async def add(self, example: EvalExample) -> None: ...


class EpisodicMemoryRepository(NulRejectingRepository, ABC):
    @abstractmethod
    async def record(self, episode: Episode) -> None: ...

    @abstractmethod
    async def recent(self, tenant_id: str, user_id: str, *, limit: int = 5) -> list[Episode]: ...


class CheckpointerFactory(ABC):
    async def ping(self, *, timeout_s: float = 2.0) -> bool:
        """Readiness of the checkpointer's own connection pool; True when it has none (memory)."""
        return True

    @abstractmethod
    def open(self) -> AbstractAsyncContextManager[BaseCheckpointSaver]:
        """Yield a ready saver for the app lifetime (memory, or an AsyncPostgresSaver on a pool)."""
