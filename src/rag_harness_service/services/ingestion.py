"""Asynchronous ingestion: submit validates synchronously, then a tracked task does the work."""

import asyncio
import hashlib
import logging
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

from rag_harness_service.core.config import Settings
from rag_harness_service.core.exceptions import (
    ClearanceExceededError,
    IngestionError,
    InvalidRequestError,
    JobNotFoundError,
    PayloadTooLargeError,
    ServiceError,
)
from rag_harness_service.core.observability import trace_scope
from rag_harness_service.core.resilience import BreakerRegistry
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.core.text import NUL, strip_nul
from rag_harness_service.gateway.embeddings import build_embedder, embedding_identity
from rag_harness_service.gateway.errors import KINDS, describe_upstream_error, upstream_failure
from rag_harness_service.gateway.types import ModelProvider
from rag_harness_service.models.domain import (
    DOC_ID_RE,
    ChunkRecord,
    DocumentInfo,
    IngestJob,
    JobStatus,
)
from rag_harness_service.pipelines.ingestion.chunking import chunk_text
from rag_harness_service.pipelines.ingestion.embedding import embed_in_batches
from rag_harness_service.pipelines.ingestion.parsers import check_suffix, parse_bytes
from rag_harness_service.repositories.base import JobRepository, VectorRepository
from rag_harness_service.services import document_policy
from rag_harness_service.services.ingestion_retry import is_transient, retry_delay

logger = logging.getLogger(__name__)

MAX_ERROR_LENGTH = 500


def content_doc_id(content: bytes) -> str:
    """Default doc_id: a content hash, never the filename."""
    return hashlib.sha256(content).hexdigest()[:32]


def _public_error(exc: Exception, attempts: int = 1) -> str:
    """Job errors are client-visible: only our typed errors keep their text; others are generic."""
    if isinstance(exc, ServiceError):
        kind = exc.details.get("kind")
        suffix = f" (kind={kind})" if isinstance(kind, str) and kind in KINDS else ""
        text = strip_nul(f"{exc.code}: {exc}{suffix}")[:MAX_ERROR_LENGTH]
    else:
        text = f"ingestion failed ({type(exc).__name__})"[:MAX_ERROR_LENGTH]
    if attempts > 1:
        text += f" (after {attempts} attempts)"
    return text


class _IngestRetryExhaustedError(Exception):
    """Internal: `_ingest_with_retry` re-raises the real error with the attempt count attached."""

    def __init__(self, *, attempts: int) -> None:
        super().__init__("ingest retry exhausted")
        self.attempts = attempts


class IngestionService:
    def _check_replace_allowed(
        self,
        identity: Identity,
        existing: DocumentInfo | None,
        new: Classification,
    ) -> None:
        """Replace policy for an existing (tenant, doc_id); sync to run under the repo lock."""
        document_policy.check_replace(identity, existing, new, admin_role=self._settings.admin_role)

    def __init__(
        self,
        *,
        settings: Settings,
        vectors: VectorRepository,
        jobs: JobRepository,
        models: ModelProvider,
        breakers: BreakerRegistry,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self._settings = settings
        self._vectors = vectors
        self._jobs = jobs
        self._models = models
        self._breakers = breakers
        self._sleep = sleep if sleep is not None else asyncio.sleep
        self._tasks: set[asyncio.Task[None]] = set()
        self._jobs_by_task: dict[asyncio.Task[None], IngestJob] = {}
        self._slots = asyncio.Semaphore(settings.ingest_max_concurrent_jobs)

    async def submit(
        self,
        identity: Identity,
        *,
        filename: str,
        content: bytes,
        classification: Classification,
        doc_id: str | None = None,
        content_type: str | None = None,
    ) -> IngestJob:
        if len(content) > self._settings.max_upload_bytes:
            raise PayloadTooLargeError(
                "upload exceeds the size limit",
                details={"max_bytes": self._settings.max_upload_bytes},
            )
        if NUL in filename:  # also checked at the repository; fail as a 422 before any work
            raise InvalidRequestError("filename must not contain the NUL character (U+0000)")
        check_suffix(filename)
        if not identity.can_access(classification):
            raise ClearanceExceededError(
                "classification exceeds the caller's clearance",
                details={"classification": classification.value},
            )
        resolved_doc_id = doc_id if doc_id is not None else content_doc_id(content)
        if not DOC_ID_RE.fullmatch(resolved_doc_id):
            raise InvalidRequestError("doc_id must match [A-Za-z0-9._-]{1,128}")
        # Fast 4xx for the common case; the atomic guard in _ingest closes the race.
        self._check_replace_allowed(
            identity,
            await self._vectors.get_document(identity.tenant_id, resolved_doc_id),
            classification,
        )
        embedding_model = embedding_identity(self._settings.embedding_spec)

        now = datetime.now(UTC)
        job = IngestJob(
            job_id=uuid.uuid4().hex,
            tenant_id=identity.tenant_id,
            user_id=identity.user_id,
            doc_id=resolved_doc_id,
            source_name=filename,
            classification=classification,
            status=JobStatus.QUEUED,
            created_at=now,
            updated_at=now,
        )
        await self._jobs.create(
            job, max_active_per_tenant=self._settings.ingest_max_active_jobs_per_tenant
        )
        task = asyncio.create_task(
            self._run(identity, job, content, content_type, embedding_model),
            name=f"ingest-{job.job_id}",
        )
        self._tasks.add(task)
        self._jobs_by_task[task] = job
        task.add_done_callback(self._forget_task)
        return job

    def _forget_task(self, task: asyncio.Task[None]) -> None:
        self._tasks.discard(task)
        self._jobs_by_task.pop(task, None)

    def active_job_keys(self) -> list[tuple[str, str]]:
        """(tenant_id, job_id) of every job this process is working on (for lease heartbeats)."""
        return [(job.tenant_id, job.job_id) for job in self._jobs_by_task.values()]

    async def get_job(self, identity: Identity, job_id: str) -> IngestJob:
        job = await self._jobs.get(identity.tenant_id, job_id)
        if job is None:
            raise JobNotFoundError("job not found", details={"job_id": job_id})
        return job

    async def wait_idle(self) -> None:
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    async def aclose(self) -> None:
        """Cancel pending work; each cancelled job is recorded as failed by _run."""
        tasks = list(self._tasks)
        pending_jobs = [self._jobs_by_task[task] for task in tasks if task in self._jobs_by_task]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        # A task cancelled before its first step never ran _run; close its job out here.
        for job in pending_jobs:
            current = await self._jobs.get(job.tenant_id, job.job_id)
            if current and current.status in (JobStatus.QUEUED, JobStatus.RUNNING):
                await self._mark_failed(
                    current, "CancelledError: ingestion cancelled during shutdown"
                )

    async def _run(
        self,
        identity: Identity,
        job: IngestJob,
        content: bytes,
        content_type: str | None,
        embedding_model: str,
    ) -> None:
        try:
            # The job stays QUEUED while it waits for a slot; cancelling it here marks it failed.
            # The job id is the trace id of its embedding calls (x-litellm-trace-id). The scope is
            # bound here, in the coroutine that owns the whole job.
            with trace_scope(job.job_id):
                async with self._slots:
                    await self._jobs.update(job.tenant_id, job.job_id, status=JobStatus.RUNNING)
                    chunk_count = await self._ingest_with_retry(
                        identity, job, content, content_type, embedding_model
                    )
                    await self._jobs.update(
                        job.tenant_id,
                        job.job_id,
                        status=JobStatus.COMPLETED,
                        chunk_count=chunk_count,
                    )
        except asyncio.CancelledError:
            await self._mark_failed(job, "CancelledError: ingestion cancelled during shutdown")
            raise
        except _IngestRetryExhaustedError as exhausted:
            # `__cause__` is always set (raised via `raise ... from exc`).
            exc = exhausted.__cause__ if exhausted.__cause__ is not None else exhausted
            self._log_failure(job, exc)
            await self._mark_failed(job, _public_error(exc, attempts=exhausted.attempts))
        except Exception as exc:
            self._log_failure(job, exc)
            await self._mark_failed(job, _public_error(exc))

    def _log_failure(self, job: IngestJob, exc: Exception) -> None:
        if isinstance(exc, ServiceError):
            # One line: kind and class only. The chained exception text (it can carry an
            # upstream response) and the traceback stay at DEBUG.
            logger.error(
                "ingest job %s failed (upstream kind=%s, %s)",
                job.job_id,
                describe_upstream_error(exc)["kind"],
                type(exc).__name__,
            )
            logger.debug("ingest job %s failure detail", job.job_id, exc_info=exc)
        else:
            logger.error(
                "ingest job %s failed (upstream kind=%s, %s)",
                job.job_id,
                describe_upstream_error(exc)["kind"],
                type(exc).__name__,
                exc_info=exc,
            )

    async def _ingest_with_retry(
        self,
        identity: Identity,
        job: IngestJob,
        content: bytes,
        content_type: str | None,
        embedding_model: str,
    ) -> int:
        """Run `_ingest` up to `ingest_retry_max_attempts` times, re-running the whole job after a
        transient upstream failure. The slot (`self._slots`) is held across the wait on purpose: it
        keeps the tenant's concurrency honest while the job is still active. Cancellation during the
        sleep propagates (and `_run` marks the job failed exactly as for any other cancel)."""
        settings = self._settings
        max_attempts = settings.ingest_retry_max_attempts
        attempt = 1
        while True:
            try:
                return await self._ingest(identity, job, content, content_type, embedding_model)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if not is_transient(exc) or attempt >= max_attempts:
                    # Permanent error, or retries exhausted. Re-raise untouched so `_run` fails
                    # exactly as today, but record the final attempt count via the wrapper so the
                    # public error can carry "(after N attempts)".
                    raise _IngestRetryExhaustedError(attempts=attempt) from exc
                delay = retry_delay(
                    job.job_id,
                    attempt,
                    settings.ingest_retry_base_seconds,
                    settings.ingest_retry_max_seconds,
                )
                logger.warning(
                    "ingest job %s transient failure (attempt %d of %d, kind=%s): "
                    "retrying in %.2fs",
                    job.job_id,
                    attempt,
                    max_attempts,
                    describe_upstream_error(exc)["kind"],
                    delay,
                )
                await self._sleep(delay)
                attempt += 1

    async def _ingest(
        self,
        identity: Identity,
        job: IngestJob,
        content: bytes,
        content_type: str | None,
        embedding_model: str,
    ) -> int:
        settings = self._settings
        parsed = await asyncio.to_thread(
            parse_bytes, content, filename=job.source_name, content_type=content_type
        )
        if not parsed.text.strip():
            raise IngestionError("no text could be extracted from the document")
        texts = await asyncio.to_thread(
            chunk_text,
            parsed.text,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        if not texts:
            raise IngestionError("document produced no chunks")
        spec = settings.embedding_spec
        alias = spec.alias
        try:
            vectors = await embed_in_batches(
                build_embedder(self._models, spec),
                texts,
                batch_size=settings.embed_batch_size,
                concurrency=settings.embed_concurrency,
                breaker=self._breakers.get(f"embed:{alias}"),
            )
        except ServiceError:  # includes CircuitOpenError and the malformed-response tollgate
            raise
        except Exception as exc:  # the same classification as the query path (its own log line)
            raise upstream_failure(exc, alias=alias, what="embedding call") from exc
        records = [
            ChunkRecord(
                tenant_id=job.tenant_id,
                doc_id=job.doc_id,
                chunk_id=f"{job.doc_id}#{index:05d}",
                text=text,
                embedding=tuple(float(value) for value in vector),
                classification=job.classification,
                metadata={
                    **parsed.metadata,
                    "source_name": job.source_name,
                    "chunk_index": str(index),
                    "embedding_model": embedding_model,
                },
                embedding_model=embedding_model,
            )
            for index, (text, vector) in enumerate(zip(texts, vectors, strict=True))
        ]
        return await self._vectors.upsert_document(
            job.tenant_id,
            job.doc_id,
            records,
            owner_user_id=identity.user_id,
            source_name=job.source_name,
            guard=lambda existing: self._check_replace_allowed(
                identity, existing, job.classification
            ),
        )

    async def _mark_failed(self, job: IngestJob, error: str) -> None:
        try:
            await self._jobs.update(job.tenant_id, job.job_id, status=JobStatus.FAILED, error=error)
        except Exception:
            logger.exception("could not record failure of ingest job %s", job.job_id)
