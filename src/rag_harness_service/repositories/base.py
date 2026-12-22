"""Repository contracts. Every method is async and takes tenant_id explicitly, except methods
whose name says they are cross-tenant maintenance (never reachable from a request)."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Final

from langgraph.checkpoint.base import BaseCheckpointSaver

from rag_harness_service.authz.scope import VisibilityScope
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
    LexicalTerm,
    ParentBlock,
    SearchHit,
    StoredUpload,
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


@dataclass(frozen=True, slots=True)
class Bm25Params:
    k1: float
    b: float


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
        parents: Sequence[ParentBlock] = (),
        chunker_version: str | None = None,
        job_id: str | None = None,
    ) -> int:
        """Atomically replace ALL chunks of (tenant_id, doc_id); returns chunks written.
        ValueError, nothing written, if: chunks is empty; a chunk's tenant_id/doc_id differs from
        the arguments; chunk_ids repeat; chunks disagree on classification,
        department, region, tags, embedding_model or len(embedding); embedding_model is empty; the
        dimension is not 1..16000.
        Lexical data, also ValueError with nothing written, when: chunks disagree on
        analyzer_version; an analyzer_version or chunker_version is the empty string; a chunk WITH
        analyzer_version has term_count != sum(terms.values()), a tf < 1 or an empty term; a chunk
        WITHOUT analyzer_version carries terms, identifiers or a term_count; an identifier has
        count < 1, an empty kind or value, or repeats a (kind, value) within its chunk; a
        ParentBlock id does not match PARENT_ID_RE; parent_ids repeat; a chunk's parent_id names no
        provided ParentBlock; a ParentBlock is referenced by no chunk.
        Terms, identifiers and parents are replaced atomically with the chunks under the same lock.
        DocumentInfo.analyzer_version = the chunks' analyzer_version; .chunker_version = the
        argument. Chunks returned by a search carry EMPTY terms/identifiers (the stamp, term_count
        and parent_id are kept): only upserts carry them.
        A new document is owned by owner_user_id; a replacement keeps owner and created_at.
        guard runs under the per-(tenant, doc_id) write lock with the existing DocumentInfo (None if
        absent) BEFORE anything changes; whatever it raises propagates and nothing changes.
        With job_id, the write also completes that ingest job (status completed, this chunk count,
        error None) in the SAME transaction, and only while it is queued or running: otherwise
        JobNotActiveError and nothing changes. This is the only way a job becomes completed by
        ingestion, so a committed document is never written again by a re-run of its job."""

    @abstractmethod
    async def get_document_unscoped(self, tenant_id: str, doc_id: str) -> DocumentInfo | None:
        """UNSCOPED read of one document row: it returns a row the caller may not be allowed to
        see. Only the callers in the caller allowlist of tests/authz/test_authz_memory_gate.py
        may use it (a source scan fails on any other); a path that returns the row to a user
        uses `get_visible_document`."""

    @abstractmethod
    async def get_visible_document(
        self, tenant_id: str, doc_id: str, *, scope: VisibilityScope
    ) -> DocumentInfo | None:
        """The document when `scope` allows it; None when it is hidden OR missing, with no
        difference a caller could observe."""

    @abstractmethod
    async def visible_doc_ids(
        self, tenant_id: str, doc_ids: Sequence[str], *, scope: VisibilityScope
    ) -> frozenset[str]:
        """The subset of `doc_ids` that exist in the tenant AND that `scope` allows."""

    async def get_document_classification(
        self, tenant_id: str, doc_id: str
    ) -> Classification | None:
        info = await self.get_document_unscoped(tenant_id, doc_id)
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
        scope: VisibilityScope,
        top_k: int,
    ) -> list[SearchHit]:
        """Filter by tenant AND the caller's visibility scope AND (embedding_model,
        len(query_embedding)) FIRST, then rank by cosine score descending, ties by chunk_id
        ascending (codepoint order). EXACT: never an approximate index. A zero-norm query or chunk
        scores 0.0. top_k <= 0 returns []. Hit chunks carry the document's CURRENT
        classification and attributes."""

    @abstractmethod
    async def count_stale_embeddings(
        self,
        tenant_id: str,
        *,
        embedding_model: str,
        embedding_dim: int,
        scope: VisibilityScope,
    ) -> int:
        """Chunks in READABLE documents embedded with another model or dimension (so invisible to
        search). Never counts unreadable documents: no existence oracle."""

    @abstractmethod
    async def search_lexical(
        self,
        tenant_id: str,
        terms: Sequence[LexicalTerm],
        *,
        analyzer_version: str,
        embedding_model: str,
        query_embedding: Sequence[float],
        scope: VisibilityScope,
        top_k: int,
        params: Bm25Params,
    ) -> list[SearchHit]:
        """BM25 over chunks that are VISIBLE (tenant AND the visibility scope) AND searchable
        under (embedding_model, len(query_embedding)) AND stamped with analyzer_version. N, avgdl
        and every df are computed over exactly that set at query time: a document the caller cannot
        read never changes a score. Terms are deduplicated by key; a group scores as ONE term
        (tf = sum of member tfs; df = chunks containing any member).
        score = sum_g idf_g * tf*(k1+1) / (tf + k1*(1 - b + b*len/avgdl)),
        idf_g = ln(1 + (N - df + 0.5)/(df + 0.5)). Only chunks matching >= 1 term. Order: score
        desc, chunk_id asc (codepoint). hit.score = BM25; hit.dense_score = cosine to
        query_embedding (0.0 for a zero vector). top_k <= 0 or no terms -> []."""

    @abstractmethod
    async def search_identifiers(
        self,
        tenant_id: str,
        values: Sequence[str],
        *,
        analyzer_version: str,
        embedding_model: str,
        query_embedding: Sequence[float],
        scope: VisibilityScope,
        top_k: int,
    ) -> list[SearchHit]:
        """Exact match of normalized identifier values over the same visible+searchable+stamped
        set. Order: DISTINCT query values matched desc, total occurrences desc, chunk_id asc.
        hit.score = distinct matched count; hit.dense_score = cosine."""

    @abstractmethod
    async def get_parent_blocks(
        self,
        tenant_id: str,
        keys: Sequence[tuple[str, str]],
        *,
        scope: VisibilityScope,
    ) -> dict[tuple[str, str], str]:
        """(doc_id, parent_id) -> text for READABLE documents only; unknown or unreadable keys are
        simply absent (no existence oracle)."""

    @abstractmethod
    async def count_stale_analyzer(
        self,
        tenant_id: str,
        *,
        analyzer_version: str,
        embedding_model: str,
        embedding_dim: int,
        scope: VisibilityScope,
    ) -> int:
        """Readable, searchable chunks whose analyzer_version differs (NULL included)."""

    @abstractmethod
    async def list_document_ids(
        self, tenant_id: str, *, after: str | None = None, limit: int = 1000
    ) -> list[str]:
        """Every doc id (any classification) ascending in CODEPOINT order after `after`, at most
        `limit` (<= 0 -> []). MAINTENANCE/EVAL ONLY: an existence oracle by design; a source-scan
        test allows only the callers in its allowlist (today the eval runner)."""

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
        """JobNotFoundError if absent. A finished (completed or failed) job keeps its status:
        JobNotActiveError on an attempt to change it. error is overwritten (None clears it);
        chunk_count is kept when None; updated_at is refreshed; the lease is refreshed."""

    @abstractmethod
    async def count_active(self, tenant_id: str) -> int: ...

    @abstractmethod
    async def heartbeat(self, keys: Sequence[tuple[str, str]]) -> int:
        """Refresh the lease of these (tenant_id, job_id) if still queued/running; returns count."""

    @abstractmethod
    async def fail_stale(self, *, lease_seconds: float) -> int:
        """CROSS-TENANT maintenance: every queued/running job whose lease is at least
        max(lease_seconds, MIN_STALE_LEASE_SECONDS) old becomes failed with the fixed
        INGEST_INTERRUPTED_ERROR text, and the upload of every job that is (or just became) in a
        terminal state is deleted. Returns the number failed. Never request-reachable."""

    @abstractmethod
    async def claim_stale(
        self, *, lease_seconds: float, max_recoveries: int, limit: int
    ) -> list[tuple[str, str]]:
        """CROSS-TENANT maintenance: return the (tenant_id, job_id) keys of stale queued/running
        jobs that HAVE a stored upload whose recovery_count is below the clamped maximum, so a
        restarted service can resume them. Returns only keys, never content. Never
        request-reachable. The lease is floored at MIN_STALE_LEASE_SECONDS (NULL/NaN included),
        max_recoveries is clamped to [1, 10] and limit to [1, 100]. Claiming sets the job queued
        with error None, refreshes its lease, and
        increments the upload's recovery_count."""


class BlobStore(NulRejectingRepository, ABC):
    """The stored upload bytes, one row per queued/running job, scoped by tenant (RLS on Postgres).
    NUL in content_type or submitter_roles is refused exactly like every other repository."""

    @abstractmethod
    async def put(self, upload: StoredUpload) -> None:
        """Store the upload. ValueError if (tenant_id, job_id) already has one. The matching job
        row must already exist (Postgres enforces it via the foreign key)."""

    @abstractmethod
    async def get(self, tenant_id: str, job_id: str) -> StoredUpload | None: ...

    @abstractmethod
    async def delete(self, tenant_id: str, job_id: str) -> bool:
        """Remove the upload; True when a row was removed, False when none matched."""


class TraceRepository(NulRejectingRepository, ABC):
    @abstractmethod
    async def save(self, record: TraceRecord) -> None: ...  # idempotent on (tenant_id, trace_id)

    @abstractmethod
    async def get(self, tenant_id: str, trace_id: str) -> TraceRecord | None: ...

    @abstractmethod
    async def list_for_thread(self, tenant_id: str, thread_id: str) -> list[TraceRecord]: ...

    @abstractmethod
    async def thread_source_doc_ids(
        self, tenant_id: str, user_id: str, thread_id: str, *, through: str | None = None
    ) -> frozenset[str]:
        """The document ids behind `user_id`'s own answered turns of an (external) thread: the
        union of `retrieved_doc_ids` and `source_doc_ids` over their traces. Two users of one
        tenant may share a
        thread id, so the user filter is part of the key. `through` is a trace id: only that
        trace and the ones before it (creation order, then trace id) count; a `through` that is
        not one of this user's traces in the thread is a ValueError. Unscoped by design: it
        reports what was retrieved, and the caller decides what may still be read."""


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
