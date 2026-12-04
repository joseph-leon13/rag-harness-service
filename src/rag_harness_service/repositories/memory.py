"""In-memory repository implementations (phase 1). Every read and write is tenant-scoped."""

import asyncio
import dataclasses
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

import numpy as np

from rag_harness_service.core.exceptions import JobNotFoundError
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import (
    ChunkRecord,
    EvalExample,
    FeedbackCandidateState,
    FeedbackRecord,
    IngestJob,
    JobStatus,
    SearchHit,
    TraceRecord,
)
from rag_harness_service.repositories.base import (
    EvalDatasetRepository,
    FeedbackRepository,
    JobRepository,
    TraceRepository,
    VectorRepository,
)


class InMemoryVectorRepository(VectorRepository):
    """dict[tenant][doc_id] -> chunks. A doc_id is only ever addressed inside one tenant."""

    def __init__(self) -> None:
        self._store: dict[str, dict[str, list[ChunkRecord]]] = {}
        self._lock = asyncio.Lock()

    async def upsert_document(
        self,
        tenant_id: str,
        doc_id: str,
        chunks: Sequence[ChunkRecord],
        *,
        guard: Callable[[Classification | None], None] | None = None,
    ) -> int:
        for chunk in chunks:
            if chunk.tenant_id != tenant_id or chunk.doc_id != doc_id:
                raise ValueError("chunk tenant_id/doc_id does not match the upsert target")
        async with self._lock:
            if guard is not None:
                guard(self._classification_of(tenant_id, doc_id))
            self._store.setdefault(tenant_id, {})[doc_id] = list(chunks)
        return len(chunks)

    def _classification_of(self, tenant_id: str, doc_id: str) -> Classification | None:
        chunks = self._store.get(tenant_id, {}).get(doc_id)
        if not chunks:
            return None
        return max((chunk.classification for chunk in chunks), key=lambda c: c.rank)

    async def get_document_classification(
        self, tenant_id: str, doc_id: str
    ) -> Classification | None:
        async with self._lock:
            return self._classification_of(tenant_id, doc_id)

    async def delete_document(self, tenant_id: str, doc_id: str) -> int:
        async with self._lock:
            removed = self._store.get(tenant_id, {}).pop(doc_id, [])
        return len(removed)

    async def search(
        self,
        tenant_id: str,
        query_embedding: Sequence[float],
        *,
        allowed_classifications: frozenset[Classification],
        top_k: int,
    ) -> list[SearchHit]:
        if top_k <= 0:
            return []
        query = np.asarray(query_embedding, dtype=float)
        query_norm = float(np.linalg.norm(query))
        async with self._lock:
            # Filter by tenant AND classification before any scoring/ranking.
            candidates = [
                chunk
                for chunks in self._store.get(tenant_id, {}).values()
                for chunk in chunks
                if chunk.classification in allowed_classifications
                and len(chunk.embedding) == query.shape[0]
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

    async def count(self, tenant_id: str) -> int:
        async with self._lock:
            return sum(len(chunks) for chunks in self._store.get(tenant_id, {}).values())


class InMemoryJobRepository(JobRepository):
    def __init__(self) -> None:
        self._jobs: dict[tuple[str, str], IngestJob] = {}
        self._lock = asyncio.Lock()

    async def create(self, job: IngestJob) -> None:
        async with self._lock:
            key = (job.tenant_id, job.job_id)
            if key in self._jobs:
                raise ValueError(f"job already exists: {job.job_id}")
            self._jobs[key] = job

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
            updated = dataclasses.replace(
                current,
                status=status,
                error=error,
                chunk_count=current.chunk_count if chunk_count is None else chunk_count,
                updated_at=datetime.now(UTC),
            )
            self._jobs[(tenant_id, job_id)] = updated
            return updated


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


class InMemoryFeedbackRepository(FeedbackRepository):
    def __init__(self) -> None:
        self._records: list[FeedbackRecord] = []

    async def add(self, record: FeedbackRecord) -> None:
        self._records.append(record)

    async def list_for_tenant(
        self, tenant_id: str, *, candidate_state: FeedbackCandidateState | None = None
    ) -> list[FeedbackRecord]:
        return [
            record
            for record in self._records
            if record.tenant_id == tenant_id
            and (candidate_state is None or record.candidate_state == candidate_state)
        ]


class InMemoryEvalDatasetRepository(EvalDatasetRepository):
    def __init__(self) -> None:
        self._examples: list[EvalExample] = []

    async def list_for_tenant(self, tenant_id: str) -> list[EvalExample]:
        return [example for example in self._examples if example.tenant_id == tenant_id]

    async def add(self, example: EvalExample) -> None:
        self._examples.append(example)
