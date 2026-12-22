"""In-memory repository implementations: the reference semantics the Postgres ones must match.
Every read and write is tenant-scoped."""

import asyncio
import dataclasses
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np

from rag_harness_service.authz.predicate import DocAttributes
from rag_harness_service.authz.scope import VisibilityScope
from rag_harness_service.core.exceptions import (
    CandidateNotPendingError,
    IngestCapacityError,
    JobNotActiveError,
    unavailable,
)
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import (
    PARENT_ID_RE,
    ChunkRecord,
    DocumentInfo,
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
from rag_harness_service.repositories import memory_lexical
from rag_harness_service.repositories.base import (
    INGEST_INTERRUPTED_ERROR,
    MIN_STALE_LEASE_SECONDS,
    BlobStore,
    Bm25Params,
    DocumentGuard,
    EvalDatasetRepository,
    FeedbackRepository,
    JobRepository,
    MutationGuard,
    TraceRepository,
    VectorRepository,
)
from rag_harness_service.repositories.memory_scope import visible_entries

MAX_EMBEDDING_DIM = 16_000  # pgvector's storage limit for the vector type
ACTIVE_JOB_STATUSES = (JobStatus.QUEUED, JobStatus.RUNNING)


@dataclass(frozen=True, slots=True)
class _DocEntry:
    info: DocumentInfo
    chunks: tuple[ChunkRecord, ...]  # full records: terms and identifiers included
    parents: tuple[ParentBlock, ...]


def _validate_lexical(
    chunks: Sequence[ChunkRecord], parents: Sequence[ParentBlock], chunker_version: str | None
) -> None:
    """The lexical half of the upsert contract (shared with the Postgres repository)."""
    versions = {chunk.analyzer_version for chunk in chunks}
    if len(versions) != 1:
        raise ValueError("chunks of one document must share one analyzer_version")
    (analyzer_version,) = versions
    if analyzer_version == "" or chunker_version == "":
        raise ValueError("analyzer_version and chunker_version must not be the empty string")
    for chunk in chunks:
        if analyzer_version is None:
            if chunk.terms or chunk.identifiers or chunk.term_count is not None:
                raise ValueError(
                    "a chunk without analyzer_version must not carry terms, identifiers "
                    "or term_count"
                )
        else:
            for term, tf in chunk.terms.items():
                if not term or isinstance(tf, bool) or not isinstance(tf, int) or tf < 1:
                    raise ValueError("every term needs a non-empty text and an integer tf >= 1")
            if chunk.term_count != sum(chunk.terms.values()):
                raise ValueError("term_count must equal sum(terms.values())")
        seen: set[tuple[str, str]] = set()
        for occurrence in chunk.identifiers:
            if not occurrence.kind or not occurrence.value:
                raise ValueError("an identifier needs a non-empty kind and value")
            if (
                isinstance(occurrence.count, bool)
                or not isinstance(occurrence.count, int)
                or occurrence.count < 1
            ):
                raise ValueError("an identifier count must be an integer >= 1")
            key = (occurrence.kind, occurrence.value)
            if key in seen:
                raise ValueError("an identifier (kind, value) repeats within one chunk")
            seen.add(key)
    parent_ids = [parent.parent_id for parent in parents]
    if not all(PARENT_ID_RE.fullmatch(parent_id) for parent_id in parent_ids):
        raise ValueError("a parent_id does not match PARENT_ID_RE")
    if len(set(parent_ids)) != len(parent_ids):
        raise ValueError("parent_ids must be unique within a document")
    referenced = {chunk.parent_id for chunk in chunks if chunk.parent_id is not None}
    if not referenced <= set(parent_ids):
        raise ValueError("a chunk's parent_id names no provided ParentBlock")
    if not set(parent_ids) <= referenced:
        raise ValueError("a ParentBlock is referenced by no chunk")


def _validate_chunks(
    tenant_id: str,
    doc_id: str,
    chunks: Sequence[ChunkRecord],
    parents: Sequence[ParentBlock] = (),
    chunker_version: str | None = None,
) -> None:
    """The upsert contract's ValueError rules; runs before any lock so nothing is half-written."""
    _validate_dense(tenant_id, doc_id, chunks)
    _validate_lexical(chunks, parents, chunker_version)


def _validate_dense(tenant_id: str, doc_id: str, chunks: Sequence[ChunkRecord]) -> None:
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
        if (chunk.department, chunk.region, chunk.tags) != (
            first.department,
            first.region,
            first.tags,
        ):
            raise ValueError("chunks of one document must share department, region and tags")
    # a malformed attribute value is refused here, not later when a scope reads it
    DocAttributes(first.classification, first.department, first.region, first.tags)


class InMemoryVectorRepository(VectorRepository):
    """dict[tenant][doc_id] -> _DocEntry. A doc_id is only ever addressed inside one tenant. The
    DocumentInfo is the only source of classification and ownership. The entry keeps the FULL
    chunk records (terms and identifiers included); everything search returns is stripped of them,
    exactly as a SQL implementation (which never selects postings with a hit) would return it."""

    def __init__(self, *, jobs: "InMemoryJobRepository | None" = None) -> None:
        self._jobs = jobs  # needed only by upserts that complete an ingest job
        self._store: dict[str, dict[str, _DocEntry]] = {}
        self._lexical = memory_lexical.LexicalIndex()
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
        parents: Sequence[ParentBlock] = (),
        chunker_version: str | None = None,
        job_id: str | None = None,
    ) -> int:
        _validate_chunks(tenant_id, doc_id, chunks, parents, chunker_version)
        if job_id is not None and self._jobs is None:
            raise ValueError("this repository was built without a job store")
        first = chunks[0]
        async with self._lock:
            existing = self._store.get(tenant_id, {}).get(doc_id)
            existing_info = None if existing is None else existing.info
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
                analyzer_version=first.analyzer_version,
                chunker_version=chunker_version,
                department=first.department,
                region=first.region,
                tags=first.tags,
            )
            if job_id is not None:
                # Before the store changes (there is no rollback here): nothing after it can fail.
                await self._jobs.complete_active_job(tenant_id, job_id, len(chunks))
            self._store.setdefault(tenant_id, {})[doc_id] = _DocEntry(
                info, tuple(chunks), tuple(parents)
            )
            self._lexical.index_document(tenant_id, doc_id, chunks)
        return len(chunks)

    async def get_document_unscoped(self, tenant_id: str, doc_id: str) -> DocumentInfo | None:
        async with self._lock:
            entry = self._store.get(tenant_id, {}).get(doc_id)
            return None if entry is None else entry.info

    async def get_visible_document(
        self, tenant_id: str, doc_id: str, *, scope: VisibilityScope
    ) -> DocumentInfo | None:
        async with self._lock:
            entry = visible_entries(self._store, tenant_id, scope).get(doc_id)
            return None if entry is None else entry.info

    async def visible_doc_ids(
        self, tenant_id: str, doc_ids: Sequence[str], *, scope: VisibilityScope
    ) -> frozenset[str]:
        async with self._lock:
            visible = visible_entries(self._store, tenant_id, scope)
            return frozenset(doc_id for doc_id in doc_ids if doc_id in visible)

    async def delete_document(
        self, tenant_id: str, doc_id: str, *, guard: MutationGuard | None = None
    ) -> int:
        async with self._lock:
            entry = self._store.get(tenant_id, {}).get(doc_id)
            if entry is None:
                return 0
            if guard is not None:
                guard(entry.info)
            del self._store[tenant_id][doc_id]
            self._lexical.remove_document(tenant_id, doc_id)
            return len(entry.chunks)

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
            if guard is not None:
                guard(entry.info)
            updated = dataclasses.replace(
                entry.info, classification=classification, updated_at=datetime.now(UTC)
            )
            # terms, identifiers, parents and both stamps are untouched: only visibility changes
            self._store[tenant_id][doc_id] = dataclasses.replace(
                entry,
                info=updated,
                chunks=tuple(
                    dataclasses.replace(chunk, classification=classification)
                    for chunk in entry.chunks
                ),
            )
            return updated

    async def search(
        self,
        tenant_id: str,
        query_embedding: Sequence[float],
        *,
        embedding_model: str,
        scope: VisibilityScope,
        top_k: int,
    ) -> list[SearchHit]:
        if top_k <= 0:
            return []
        query = np.asarray(query_embedding, dtype=float)
        query_norm = float(np.linalg.norm(query))
        async with self._lock:
            # Filter by tenant AND the visibility scope AND (model, dimension) before scoring.
            candidates = [
                chunk
                for entry in visible_entries(self._store, tenant_id, scope).values()
                if entry.info.embedding_model == embedding_model
                and entry.info.embedding_dim == query.shape[0]
                for chunk in entry.chunks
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
            hits.append(SearchHit(chunk=chunk, score=score, dense_score=score))
        hits.sort(key=lambda hit: (-hit.score, hit.chunk.chunk_id))
        return [_without_postings(hit) for hit in hits[:top_k]]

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
        async with self._lock:
            return self._lexical.search_lexical(
                tenant_id,
                visible_entries(self._store, tenant_id, scope),
                terms,
                analyzer_version=analyzer_version,
                embedding_model=embedding_model,
                query_embedding=query_embedding,
                top_k=top_k,
                params=params,
            )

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
        async with self._lock:
            return self._lexical.search_identifiers(
                tenant_id,
                visible_entries(self._store, tenant_id, scope),
                values,
                analyzer_version=analyzer_version,
                embedding_model=embedding_model,
                query_embedding=query_embedding,
                top_k=top_k,
            )

    async def get_parent_blocks(
        self,
        tenant_id: str,
        keys: Sequence[tuple[str, str]],
        *,
        scope: VisibilityScope,
    ) -> dict[tuple[str, str], str]:
        async with self._lock:
            return memory_lexical.get_parent_blocks(
                visible_entries(self._store, tenant_id, scope), keys
            )

    async def count_stale_analyzer(
        self,
        tenant_id: str,
        *,
        analyzer_version: str,
        embedding_model: str,
        embedding_dim: int,
        scope: VisibilityScope,
    ) -> int:
        async with self._lock:
            return memory_lexical.count_stale_analyzer(
                visible_entries(self._store, tenant_id, scope),
                analyzer_version=analyzer_version,
                embedding_model=embedding_model,
                embedding_dim=embedding_dim,
            )

    async def list_document_ids(
        self, tenant_id: str, *, after: str | None = None, limit: int = 1000
    ) -> list[str]:
        async with self._lock:
            return memory_lexical.list_document_ids(
                self._store.get(tenant_id, {}), after=after, limit=limit
            )

    async def count_stale_embeddings(
        self,
        tenant_id: str,
        *,
        embedding_model: str,
        embedding_dim: int,
        scope: VisibilityScope,
    ) -> int:
        async with self._lock:
            return sum(
                entry.info.chunk_count
                for entry in visible_entries(self._store, tenant_id, scope).values()
                if (entry.info.embedding_model, entry.info.embedding_dim)
                != (embedding_model, embedding_dim)
            )

    async def count(self, tenant_id: str) -> int:
        async with self._lock:
            return sum(entry.info.chunk_count for entry in self._store.get(tenant_id, {}).values())


def _without_postings(hit: SearchHit) -> SearchHit:
    """A search hit never carries terms or identifiers (only an upsert does)."""
    chunk = hit.chunk
    if not chunk.terms and not chunk.identifiers:
        return hit
    return dataclasses.replace(hit, chunk=dataclasses.replace(chunk, terms={}, identifiers=()))


class InMemoryBlobStore(BlobStore):
    """dict[(tenant_id, job_id)] -> StoredUpload. The job repository shares one instance so its
    claim and sweep can read/bump recovery counts and delete terminal uploads through methods,
    never by reaching into the private dict."""

    def __init__(self) -> None:
        self._store: dict[tuple[str, str], StoredUpload] = {}
        self._lock = asyncio.Lock()

    async def put(self, upload: StoredUpload) -> None:
        async with self._lock:
            key = (upload.tenant_id, upload.job_id)
            if key in self._store:
                raise ValueError(f"upload already exists: {upload.job_id}")
            self._store[key] = upload

    async def get(self, tenant_id: str, job_id: str) -> StoredUpload | None:
        async with self._lock:
            return self._store.get((tenant_id, job_id))

    async def delete(self, tenant_id: str, job_id: str) -> bool:
        async with self._lock:
            return self._store.pop((tenant_id, job_id), None) is not None

    async def recovery_count(self, tenant_id: str, job_id: str) -> int | None:
        """The upload's recovery_count, or None when there is no upload. Used by claim_stale."""
        async with self._lock:
            upload = self._store.get((tenant_id, job_id))
            return None if upload is None else upload.recovery_count

    async def bump_recovery_count(self, tenant_id: str, job_id: str) -> None:
        """Increment the upload's recovery_count (the upload must exist). Used by claim_stale."""
        async with self._lock:
            key = (tenant_id, job_id)
            self._store[key] = dataclasses.replace(
                self._store[key], recovery_count=self._store[key].recovery_count + 1
            )


class InMemoryJobRepository(JobRepository):
    """Leases live in a private map (the lease is not part of IngestJob). The clock is injectable
    so lease tests need not sleep. When `uploads` is set, claim_stale considers only jobs that have
    a stored upload, and fail_stale deletes the upload of every terminal job."""

    def __init__(
        self,
        *,
        clock: Callable[[], datetime] | None = None,
        uploads: InMemoryBlobStore | None = None,
    ) -> None:
        self._jobs: dict[tuple[str, str], IngestJob] = {}
        self._leases: dict[tuple[str, str], datetime] = {}
        self._lock = asyncio.Lock()
        self._clock = clock or (lambda: datetime.now(UTC))
        self._uploads = uploads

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
                raise unavailable("job", job_id)
            if current.status not in ACTIVE_JOB_STATUSES and current.status is not status:
                raise JobNotActiveError(
                    "the ingest job already finished", details={"job_id": job_id}
                )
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

    async def complete_active_job(self, tenant_id: str, job_id: str, chunk_count: int) -> None:
        """For InMemoryVectorRepository.upsert_document only (see the VectorRepository contract)."""
        async with self._lock:
            key = (tenant_id, job_id)
            current = self._jobs.get(key)
            if current is None or current.status not in ACTIVE_JOB_STATUSES:
                raise JobNotActiveError(
                    "the ingest job is no longer active", details={"job_id": job_id}
                )
            now = self._clock()
            self._jobs[key] = dataclasses.replace(
                current,
                status=JobStatus.COMPLETED,
                error=None,
                chunk_count=chunk_count,
                updated_at=now,
            )
            self._leases[key] = now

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
            if self._uploads is not None:
                # Delete the upload of every terminal job, matching the SQL sweep's backstop.
                for (tenant_id, job_id), job in self._jobs.items():
                    if job.status in (JobStatus.FAILED, JobStatus.COMPLETED):
                        await self._uploads.delete(tenant_id, job_id)
            return failed

    async def claim_stale(
        self, *, lease_seconds: float, max_recoveries: int, limit: int
    ) -> list[tuple[str, str]]:
        async with self._lock:
            now = self._clock()
            # `>=` (not max) so NaN, like 0 and negatives, falls back to the floor
            lease = (
                lease_seconds
                if lease_seconds >= MIN_STALE_LEASE_SECONDS
                else MIN_STALE_LEASE_SECONDS
            )
            max_rec = min(max(max_recoveries, 1), 10)
            v_limit = min(max(limit, 1), 100)
            cutoff = now - timedelta(seconds=lease)
            # Stale candidates, oldest lease first, that HAVE an upload below the recovery cap.
            candidates = [
                key
                for key, job in self._jobs.items()
                if job.status in ACTIVE_JOB_STATUSES and self._leases[key] <= cutoff
            ]
            candidates.sort(key=lambda key: self._leases[key])
            claimed: list[tuple[str, str]] = []
            for key in candidates:
                if len(claimed) >= v_limit:
                    break
                if self._uploads is None:
                    continue
                recovery = await self._uploads.recovery_count(*key)
                if recovery is None or recovery >= max_rec:
                    continue  # no upload, or the job has exhausted its recoveries
                tenant_id, job_id = key
                self._jobs[key] = dataclasses.replace(
                    self._jobs[key],
                    status=JobStatus.QUEUED,
                    error=None,
                    updated_at=now,
                )
                self._leases[key] = now
                await self._uploads.bump_recovery_count(tenant_id, job_id)
                claimed.append(key)
            return claimed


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

    async def thread_source_doc_ids(
        self, tenant_id: str, user_id: str, thread_id: str, *, through: str | None = None
    ) -> frozenset[str]:
        turns = [
            record
            for record in await self.list_for_thread(tenant_id, thread_id)
            if record.user_id == user_id
        ]
        if through is not None:
            ids = [record.trace_id for record in turns]
            if through not in ids:
                raise ValueError(f"unknown trace for this thread and user: {through}")
            turns = turns[: ids.index(through) + 1]
        return frozenset(
            doc_id
            for record in turns
            for doc_id in (*record.retrieved_doc_ids, *record.source_doc_ids)
        )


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
                raise unavailable("feedback", feedback_id)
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
