"""Asynchronous ingestion: submit validates synchronously, then a tracked task does the work."""

import asyncio
import hashlib
import logging
import uuid
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime

from rag_harness_service.core.config import Settings
from rag_harness_service.core.exceptions import (
    CircuitOpenError,
    ClearanceExceededError,
    IngestionError,
    InvalidRequestError,
    JobNotFoundError,
    PayloadTooLargeError,
    ServiceError,
    ServiceUnavailableError,
)
from rag_harness_service.core.observability import telemetry_span, trace_scope
from rag_harness_service.core.resilience import BreakerRegistry, CircuitBreaker
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.core.telemetry import count_ingest_job, count_ingest_retry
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
    StoredUpload,
)
from rag_harness_service.pipelines.ingestion.chunking import chunk_text
from rag_harness_service.pipelines.ingestion.embedding import embed_in_batches
from rag_harness_service.pipelines.ingestion.parsers import check_suffix, parse_bytes
from rag_harness_service.repositories.base import BlobStore, JobRepository, VectorRepository
from rag_harness_service.repositories.postgres.transient import is_transient_database_error
from rag_harness_service.services import document_policy
from rag_harness_service.services.ingestion_retry import is_transient, retry_delay

logger = logging.getLogger(__name__)

MAX_ERROR_LENGTH = 500

# Fixed public error texts for durable-upload failure paths. They never carry content or the
# upload, and are the only way these two conditions reach a job row (and, eventually, a client).
INGEST_UPLOAD_STORE_FAILED_ERROR = (
    "INGEST_UPLOAD_NOT_STORED: the upload could not be stored; submit the document again"
)
INGEST_UPLOAD_MISSING_ERROR = (
    "INGEST_UPLOAD_MISSING: the stored upload is gone; submit the document again"
)
INGEST_UPLOAD_CORRUPT_ERROR = (
    "INGEST_UPLOAD_CORRUPT: the stored upload failed its integrity check; submit the document again"
)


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


def _retry_kind(exc: Exception) -> str:
    """The metric label of a retried failure: an open breaker, a database blip, or the upstream
    kind (a fixed enum; see core.telemetry)."""
    if isinstance(exc, CircuitOpenError):
        return "circuit_open"
    if is_transient_database_error(exc):
        return "database"
    return describe_upstream_error(exc)["kind"]


class _IngestRetryExhaustedError(Exception):
    """Internal: `_ingest_with_retry` re-raises the real error with the attempt count attached."""

    def __init__(self, *, attempts: int) -> None:
        super().__init__("ingest retry exhausted")
        self.attempts = attempts


class _LeftForRecoveryError(Exception):
    """Internal: a job status write could not be made. The job is NOT failed and its upload is
    kept: like a crash, recovery claims it once its lease lapses and re-runs it (the store step is
    an idempotent upsert), within its recovery budget; past that budget the sweep fails it."""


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
        blobs: BlobStore,
        models: ModelProvider,
        breakers: BreakerRegistry,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self._settings = settings
        self._vectors = vectors
        self._jobs = jobs
        self._blobs = blobs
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
        # Store the bytes BEFORE replying 202 (and before the task starts), so an accepted upload
        # survives a crash/restart and can be resumed from the stored bytes.
        upload = StoredUpload(
            tenant_id=identity.tenant_id,
            job_id=job.job_id,
            content=content,
            content_type=content_type,
            content_sha256=hashlib.sha256(content).hexdigest(),
            submitter_clearance=identity.clearance,
            submitter_roles=identity.roles,
        )
        store_error: str | None = None
        try:
            await self._blobs.put(upload)
        except Exception as exc:
            store_error = type(exc).__name__
        if store_error is not None:
            # Handled OUTSIDE the except block: if marking the job failed also raises, its logged
            # traceback must not chain the put error, whose text may carry content or credentials.
            logger.error("ingest job %s upload store failed (%s)", job.job_id, store_error)
            await self._mark_failed(job, INGEST_UPLOAD_STORE_FAILED_ERROR)
            raise ServiceUnavailableError("the upload could not be stored; try again")
        self._start(identity, job, content, content_type, embedding_model)
        return job

    def _start(
        self,
        identity: Identity,
        job: IngestJob,
        content: bytes,
        content_type: str | None,
        embedding_model: str,
    ) -> None:
        """Create and track the ingest task (shared by submit and resume)."""
        task = asyncio.create_task(
            self._run(identity, job, content, content_type, embedding_model),
            name=f"ingest-{job.job_id}",
        )
        self._tasks.add(task)
        self._jobs_by_task[task] = job
        task.add_done_callback(self._forget_task)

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
        """Cancel pending work. A cancelled job is NOT failed: its bytes are already stored,
        so the next start (or another replica) claims it and resumes it once its lease expires."""
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def resume(self, keys: Sequence[tuple[str, str]]) -> int:
        """Resume stale jobs from their stored bytes; returns how many were started.

        Each key is (tenant_id, job_id) already claimed by the maintenance pass. Refusals (missing
        upload, sha256 mismatch, snapshot that cannot rebuild an Identity) mark the job failed with
        a fixed text, delete the bytes, and move on. A job already tracked in this process, or not
        QUEUED, is skipped. Each key is isolated: an error on one (a database blip, a poison row)
        is logged by id and class and never stops the others; that job stays queued and is claimed
        again after its lease expires, within its recovery budget."""
        started = 0
        tracked = {(job.tenant_id, job.job_id) for job in self._jobs_by_task.values()}
        for tenant_id, job_id in keys:
            if (tenant_id, job_id) in tracked:
                continue  # already tracked in this process: do not resume twice
            try:
                started += await self._resume_one(tenant_id, job_id)
            except Exception as exc:
                logger.warning("ingest job %s resume failed (%s)", job_id, type(exc).__name__)
        return started

    async def _resume_one(self, tenant_id: str, job_id: str) -> int:
        """Start one claimed job from its stored bytes: 1 when started, 0 if skipped or refused."""
        job = await self._jobs.get(tenant_id, job_id)
        if job is None or job.status is not JobStatus.QUEUED:
            return 0
        upload = await self._blobs.get(tenant_id, job_id)
        if upload is None:
            await self._refuse(job, INGEST_UPLOAD_MISSING_ERROR)
            return 0
        if hashlib.sha256(upload.content).hexdigest() != upload.content_sha256:
            await self._refuse(job, INGEST_UPLOAD_CORRUPT_ERROR)
            return 0
        try:
            identity = Identity(
                tenant_id=job.tenant_id,
                user_id=job.user_id,
                clearance=upload.submitter_clearance,
                roles=upload.submitter_roles,
            )
        except ValueError:
            await self._refuse(job, INGEST_UPLOAD_CORRUPT_ERROR)
            return 0
        logger.info("resuming ingest job %s", job.job_id)
        self._start(
            identity,
            job,
            upload.content,
            upload.content_type,
            embedding_identity(self._settings.embedding_spec),
        )
        return 1

    async def _refuse(self, job: IngestJob, error: str) -> None:
        """Terminal refusal for a job whose stored bytes cannot be resumed: fail it and drop the
        bytes (the sweep is the backstop)."""
        logger.warning("ingest job %s not resumable", job.job_id)
        await self._mark_failed(job, error)
        await self._discard_upload(job)

    async def _discard_upload(self, job: IngestJob) -> None:
        """Best-effort delete of the stored bytes; a failed delete is logged ids-only (the sweep is
        the backstop)."""
        try:
            await self._blobs.delete(job.tenant_id, job.job_id)
        except Exception as exc:
            logger.warning(
                "ingest job %s upload discard failed (%s)", job.job_id, type(exc).__name__
            )

    async def _run(
        self,
        identity: Identity,
        job: IngestJob,
        content: bytes,
        content_type: str | None,
        embedding_model: str,
    ) -> None:
        """One span and one job-outcome count per run (a cancelled run counts as cancelled)."""
        outcome = "cancelled"
        with telemetry_span("ingest.job", job_id=job.job_id) as span:
            try:
                outcome = await self._run_job(identity, job, content, content_type, embedding_model)
            finally:
                span["outcome"] = outcome
                count_ingest_job(outcome)

    async def _run_job(
        self,
        identity: Identity,
        job: IngestJob,
        content: bytes,
        content_type: str | None,
        embedding_model: str,
    ) -> str:
        try:
            # The job stays QUEUED while it waits for a slot; cancelling it leaves it for recovery,
            # never failed. The job id is the trace id of its embedding calls (x-litellm-trace-id).
            # The scope is bound here, in the coroutine that owns the whole job.
            with trace_scope(job.job_id):
                async with self._slots:
                    await self._write_status(job, status=JobStatus.RUNNING)
                    chunk_count = await self._ingest_with_retry(
                        identity, job, content, content_type, embedding_model
                    )
                    # The content is stored now: from here the job is never marked failed. A
                    # COMPLETED write that cannot be made leaves the job for recovery instead.
                    try:
                        await self._write_status(
                            job, status=JobStatus.COMPLETED, chunk_count=chunk_count
                        )
                    except _LeftForRecoveryError:
                        raise
                    except Exception as exc:
                        raise _LeftForRecoveryError() from exc
                    await self._discard_upload(job)
                    return "completed"
        except asyncio.CancelledError:
            logger.info("ingest job %s cancelled; left for recovery", job.job_id)
            raise
        except _LeftForRecoveryError as left:
            logger.error(
                "ingest job %s status write failed (%s); left for recovery",
                job.job_id,
                type(left.__cause__).__name__,
            )
            return "left_for_recovery"
        except _IngestRetryExhaustedError as exhausted:
            # `__cause__` is always set (raised via `raise ... from exc`).
            exc = exhausted.__cause__ if exhausted.__cause__ is not None else exhausted
            self._log_failure(job, exc)
            await self._mark_failed(job, _public_error(exc, attempts=exhausted.attempts))
            await self._discard_upload(job)
            return "failed"
        except Exception as exc:
            self._log_failure(job, exc)
            await self._mark_failed(job, _public_error(exc))
            await self._discard_upload(job)
            return "failed"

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
            # A parser or database error's text can quote the document, so the ERROR line carries
            # the class name only; the traceback stays at DEBUG, as for a ServiceError.
            logger.error(
                "ingest job %s failed (upstream kind=%s, %s)",
                job.job_id,
                describe_upstream_error(exc)["kind"],
                type(exc).__name__,
            )
            logger.debug("ingest job %s failure detail", job.job_id, exc_info=exc)

    async def _write_status(
        self, job: IngestJob, *, status: JobStatus, chunk_count: int | None = None
    ) -> None:
        """Write a job status, retrying a database blip with the ingest retry policy. A permanent
        error is re-raised; a blip that outlasts the attempts raises `_LeftForRecoveryError`. The
        job stays in `active_job_keys` meanwhile, so its lease is heartbeated through the waits."""
        settings = self._settings
        max_attempts = settings.ingest_retry_max_attempts
        attempt = 1
        while True:
            try:
                await self._jobs.update(
                    job.tenant_id, job.job_id, status=status, chunk_count=chunk_count
                )
                return
            except Exception as exc:
                if not is_transient_database_error(exc):
                    raise
                if attempt >= max_attempts:
                    raise _LeftForRecoveryError() from exc
                count_ingest_retry("database")
                delay = retry_delay(
                    job.job_id,
                    attempt,
                    settings.ingest_retry_base_seconds,
                    settings.ingest_retry_max_seconds,
                )
                logger.warning(
                    "ingest job %s %s status write failed (attempt %d of %d, %s): "
                    "retrying in %.2fs",
                    job.job_id,
                    status.value,
                    attempt,
                    max_attempts,
                    type(exc).__name__,
                    delay,
                )
            await self._sleep(delay)
            attempt += 1

    def _embed_breaker(self) -> CircuitBreaker:
        """The one breaker every ingest embedding call goes through (also read by the retry)."""
        return self._breakers.get(f"embed:{self._settings.embedding_spec.alias}")

    async def _ingest_with_retry(
        self,
        identity: Identity,
        job: IngestJob,
        content: bytes,
        content_type: str | None,
        embedding_model: str,
    ) -> int:
        """Run `_ingest` up to `ingest_retry_max_attempts` times, re-running the whole job after a
        transient failure. The slot (`self._slots`) is held across the wait on purpose: it keeps the
        tenant's concurrency honest while the job is still active, and the job stays in
        `active_job_keys`, so its lease is heartbeated through the wait. Cancellation during the
        sleep propagates, and `_run` leaves the job for recovery like any other cancel; a resumed
        job starts a fresh attempt budget, so one upload gets at most
        `(ingest_max_recoveries + 1) * ingest_retry_max_attempts` attempts."""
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
                # An open breaker refuses every call until its reset timeout; retrying before then
                # only spends an attempt. Whatever this failure was (the call that tripped the
                # breaker, or a refusal), wait until the breaker lets a probe through, then the
                # usual backoff, so the next attempt can be the probe or follow it.
                count_ingest_retry(_retry_kind(exc))
                delay = self._embed_breaker().seconds_until_probe() + retry_delay(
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
                breaker=self._embed_breaker(),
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
