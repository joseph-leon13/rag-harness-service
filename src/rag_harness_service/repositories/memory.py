"""In-memory repository implementations: the reference semantics the Postgres ones must match.
Every read and write is tenant-scoped."""

import asyncio
import dataclasses
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta

import numpy as np

from rag_harness_service.core.exceptions import (
    CandidateNotPendingError,
    FeedbackNotFoundError,
    IngestCapacityError,
    JobNotFoundError,
)
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import (
    ChunkRecord,
    DocumentInfo,
    EvalExample,
    FeedbackCandidateState,
    FeedbackRecord,
    IngestJob,
    JobStatus,
    SearchHit,
    TraceRecord,
)
from rag_harness_service.repositories.base import (
    INGEST_INTERRUPTED_ERROR,
    MIN_STALE_LEASE_SECONDS,
    DocumentGuard,
    EvalDatasetRepository,
    FeedbackRepository,
    JobRepository,
    MutationGuard,
    TraceRepository,
    VectorRepository,
)

MAX_EMBEDDING_DIM = 16_000  # pgvector's storage limit for the vector type
ACTIVE_JOB_STATUSES = (JobStatus.QUEUED, JobStatus.RUNNING)


def _validate_chunks(tenant_id: str, doc_id: str, chunks: Sequence[ChunkRecord]) -> None:
    """The upsert contract's ValueError rules; runs before any lock so nothing is half-written."""
    if not chunks:
        raise ValueError("a document needs at least one chunk")
    for chunk in chunks:
        if chunk.tenant_id != tenant_id or chunk.doc_id != doc_id:
            raise ValueError("chunk tenant_id/doc_id does not match the upsert target")
    if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
        raise ValueError("chunk_ids must be unique within a document")
    first = chunks[0]
    if not first.embedding_model:
        raise ValueError("embedding_model must not be empty")
    dim = len(first.embedding)
    if not 1 <= dim <= MAX_EMBEDDING_DIM:
        raise ValueError(f"embedding dimension must be 1..{MAX_EMBEDDING_DIM}, got {dim}")
    for chunk in chunks:
        if (
            chunk.classification is not first.classification
            or chunk.embedding_model != first.embedding_model
            or len(chunk.embedding) != dim
        ):
            raise ValueError(
                "chunks of one document must share classification, embedding_model and dimension"
            )


class InMemoryVectorRepository(VectorRepository):
    """dict[tenant][doc_id] -> (DocumentInfo, chunks). A doc_id is only ever addressed inside one
    tenant. The DocumentInfo is the only source of classification and ownership."""

    def __init__(self) -> None:
        self._store: dict[str, dict[str, tuple[DocumentInfo, tuple[ChunkRecord, ...]]]] = {}
        self._lock = asyncio.Lock()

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
        _validate_chunks(tenant_id, doc_id, chunks)
        first = chunks[0]
        async with self._lock:
            existing = self._store.get(tenant_id, {}).get(doc_id)
            existing_info = None if existing is None else existing[0]
            if guard is not None:
                guard(existing_info)
            now = datetime.now(UTC)
            info = DocumentInfo(
                tenant_id=tenant_id,
                doc_id=doc_id,
                owner_user_id=owner_user_id
                if existing_info is None
                else existing_info.owner_user_id,
                classification=first.classification,
                source_name=source_name,
                embedding_model=first.embedding_model,
                embedding_dim=len(first.embedding),
                chunk_count=len(chunks),
                created_at=now if existing_info is None else existing_info.created_at,
                updated_at=now,
            )
            self._store.setdefault(tenant_id, {})[doc_id] = (info, tuple(chunks))
        return len(chunks)

    async def get_document(self, tenant_id: str, doc_id: str) -> DocumentInfo | None:
        async with self._lock:
            entry = self._store.get(tenant_id, {}).get(doc_id)
            return None if entry is None else entry[0]

    async def delete_document(
        self, tenant_id: str, doc_id: str, *, guard: MutationGuard | None = None
    ) -> int:
        async with self._lock:
            entry = self._store.get(tenant_id, {}).get(doc_id)
            if entry is None:
                return 0
            if guard is not None:
                guard(entry[0])
            del self._store[tenant_id][doc_id]
            return len(entry[1])

    async def reclassify_document(
        self,
        tenant_id: str,
        doc_id: str,
        classification: Classification,
        *,
        guard: MutationGuard | None = None,
    ) -> DocumentInfo | None:
        async with self._lock:
            entry = self._store.get(tenant_id, {}).get(doc_id)
            if entry is None:
                return None
            info, chunks = entry
            if guard is not None:
                guard(info)
            updated = dataclasses.replace(
                info, classification=classification, updated_at=datetime.now(UTC)
            )
            self._store[tenant_id][doc_id] = (
                updated,
                tuple(
                    dataclasses.replace(chunk, classification=classification) for chunk in chunks
                ),
            )
            return updated

    async def search(
        self,
        tenant_id: str,
        query_embedding: Sequence[float],
        *,
        embedding_model: str,
        allowed_classifications: frozenset[Classification],
        top_k: int,
    ) -> list[SearchHit]:
        if top_k <= 0:
            return []
        query = np.asarray(query_embedding, dtype=float)
        query_norm = float(np.linalg.norm(query))
        async with self._lock:
            # Filter by tenant AND document classification AND (model, dimension) before scoring.
            candidates = [
                chunk
                for info, chunks in self._store.get(tenant_id, {}).values()
                if info.classification in allowed_classifications
                and info.embedding_model == embedding_model
                and info.embedding_dim == query.shape[0]
                for chunk in chunks
            ]
        hits = []
        for chunk in candidates:
            vector = np.asarray(chunk.embedding, dtype=float)
            norm = float(np.linalg.norm(vector))
            # Zero-norm guard: a zero vector has no direction, so it scores 0.0.
            score = (
                0.0
                if norm == 0.0 or query_norm == 0.0
                else float(vector @ query) / (norm * query_norm)
            )
            hits.append(SearchHit(chunk=chunk, score=score))
        hits.sort(key=lambda hit: (-hit.score, hit.chunk.chunk_id))
        return hits[:top_k]

    async def count_stale_embeddings(
        self,
        tenant_id: str,
        *,
        embedding_model: str,
        embedding_dim: int,
        allowed_classifications: frozenset[Classification],
    ) -> int:
        async with self._lock:
            return sum(
                info.chunk_count
                for info, _ in self._store.get(tenant_id, {}).values()
                if info.classification in allowed_classifications
                and (info.embedding_model, info.embedding_dim) != (embedding_model, embedding_dim)
            )

    async def count(self, tenant_id: str) -> int:
        async with self._lock:
            return sum(info.chunk_count for info, _ in self._store.get(tenant_id, {}).values())


class InMemoryJobRepository(JobRepository):
    """Leases live in a private map (the lease is not part of IngestJob). The clock is injectable
    so lease tests need not sleep."""

    def __init__(self, *, clock: Callable[[], datetime] | None = None) -> None:
        self._jobs: dict[tuple[str, str], IngestJob] = {}
        self._leases: dict[tuple[str, str], datetime] = {}
        self._lock = asyncio.Lock()
        self._clock = clock or (lambda: datetime.now(UTC))

    async def create(self, job: IngestJob, *, max_active_per_tenant: int | None = None) -> None:
        async with self._lock:
            key = (job.tenant_id, job.job_id)
            if key in self._jobs:
                raise ValueError(f"job already exists: {job.job_id}")
            if (
                max_active_per_tenant is not None
                and self._active_count(job.tenant_id) >= max_active_per_tenant
            ):
                raise IngestCapacityError(
                    "too many ingest jobs are already active for this tenant",
                    details={"max_active": max_active_per_tenant},
                )
            self._jobs[key] = job
            self._leases[key] = self._clock()

    def _active_count(self, tenant_id: str) -> int:
        return sum(
            1
            for (tenant, _), job in self._jobs.items()
            if tenant == tenant_id and job.status in ACTIVE_JOB_STATUSES
        )

    async def get(self, tenant_id: str, job_id: str) -> IngestJob | None:
        return self._jobs.get((tenant_id, job_id))

    async def update(
        self,
        tenant_id: str,
        job_id: str,
        *,
        status: JobStatus,
        error: str | None = None,
        chunk_count: int | None = None,
    ) -> IngestJob:
        async with self._lock:
            current = self._jobs.get((tenant_id, job_id))
            if current is None:
                raise JobNotFoundError("job not found", details={"job_id": job_id})
            now = self._clock()
            updated = dataclasses.replace(
                current,
                status=status,
                error=error,
                chunk_count=current.chunk_count if chunk_count is None else chunk_count,
                updated_at=now,
            )
            self._jobs[(tenant_id, job_id)] = updated
            self._leases[(tenant_id, job_id)] = now
            return updated

    async def count_active(self, tenant_id: str) -> int:
        async with self._lock:
            return self._active_count(tenant_id)

    async def heartbeat(self, keys: Sequence[tuple[str, str]]) -> int:
        async with self._lock:
            now = self._clock()
            refreshed = 0
            for key in keys:
                job = self._jobs.get(key)
                if job is not None and job.status in ACTIVE_JOB_STATUSES:
                    self._leases[key] = now
                    refreshed += 1
            return refreshed

    async def fail_stale(self, *, lease_seconds: float) -> int:
        async with self._lock:
            now = self._clock()
            # `>=` (not max) so NaN, like 0 and negatives, falls back to the floor
            lease = (
                lease_seconds
                if lease_seconds >= MIN_STALE_LEASE_SECONDS
                else MIN_STALE_LEASE_SECONDS
            )
            cutoff = now - timedelta(seconds=lease)
            failed = 0
            for key, job in list(self._jobs.items()):
                if job.status in ACTIVE_JOB_STATUSES and self._leases[key] <= cutoff:
                    self._jobs[key] = dataclasses.replace(
                        job, status=JobStatus.FAILED, error=INGEST_INTERRUPTED_ERROR, updated_at=now
                    )
                    failed += 1
            return failed


class InMemoryTraceRepository(TraceRepository):
    def __init__(self) -> None:
        self._traces: dict[tuple[str, str], TraceRecord] = {}

    async def save(self, record: TraceRecord) -> None:
        # Idempotent on (tenant_id, trace_id): the first write wins.
        self._traces.setdefault((record.tenant_id, record.trace_id), record)

    async def get(self, tenant_id: str, trace_id: str) -> TraceRecord | None:
        return self._traces.get((tenant_id, trace_id))

    async def list_for_thread(self, tenant_id: str, thread_id: str) -> list[TraceRecord]:
        matches = [
            record
            for (tenant, _), record in self._traces.items()
            if tenant == tenant_id and record.thread_id == thread_id
        ]
        return sorted(matches, key=lambda record: (record.created_at, record.trace_id))


class InMemoryEvalDatasetRepository(EvalDatasetRepository):
    def __init__(self) -> None:
        self._examples: dict[tuple[str, str], EvalExample] = {}

    async def list_for_tenant(self, tenant_id: str) -> list[EvalExample]:
        return [e for (tenant, _), e in self._examples.items() if tenant == tenant_id]

    async def add(self, example: EvalExample) -> None:
        key = (example.tenant_id, example.example_id)
        if key in self._examples:
            raise ValueError(f"eval example already exists: {example.example_id}")
        self._examples[key] = example


class InMemoryFeedbackRepository(FeedbackRepository):
    def __init__(self, eval_dataset: InMemoryEvalDatasetRepository | None = None) -> None:
        self._records: dict[tuple[str, str], FeedbackRecord] = {}
        self._eval = eval_dataset if eval_dataset is not None else InMemoryEvalDatasetRepository()
        self._lock = asyncio.Lock()

    async def add(self, record: FeedbackRecord) -> None:
        key = (record.tenant_id, record.feedback_id)
        if key in self._records:
            raise ValueError(f"feedback already exists: {record.feedback_id}")
        self._records[key] = record

    async def get(self, tenant_id: str, feedback_id: str) -> FeedbackRecord | None:
        return self._records.get((tenant_id, feedback_id))

    async def list_for_tenant(
        self, tenant_id: str, *, candidate_state: FeedbackCandidateState | None = None
    ) -> list[FeedbackRecord]:
        return [
            record
            for (tenant, _), record in self._records.items()
            if tenant == tenant_id
            and (candidate_state is None or record.candidate_state == candidate_state)
        ]

    async def resolve_candidate(
        self,
        tenant_id: str,
        feedback_id: str,
        *,
        decision: FeedbackCandidateState,
        reviewer_id: str,
        example: EvalExample | None,
    ) -> FeedbackRecord:
        approved = decision is FeedbackCandidateState.APPROVED
        if not approved and decision is not FeedbackCandidateState.REJECTED:
            raise ValueError("decision must be APPROVED or REJECTED")
        if approved and example is None:
            raise ValueError("an approval needs the eval example to insert")
        if not approved and example is not None:
            raise ValueError("a rejection must not carry an eval example")
        if example is not None and (
            example.tenant_id != tenant_id or example.source_feedback_id != feedback_id
        ):
            raise ValueError("eval example must belong to this tenant and source feedback")
        async with self._lock:
            current = self._records.get((tenant_id, feedback_id))
            if current is None:
                raise FeedbackNotFoundError("feedback not found")
            if current.candidate_state is not FeedbackCandidateState.PENDING_REVIEW:
                raise CandidateNotPendingError("feedback candidate is not pending review")
            if example is not None:
                # First, so a duplicate example id raises with the record still pending.
                await self._eval.add(example)
            resolved = dataclasses.replace(
                current,
                candidate_state=decision,
                reviewed_by=reviewer_id,
                reviewed_at=datetime.now(UTC),
            )
            self._records[(tenant_id, feedback_id)] = resolved
            return resolved
