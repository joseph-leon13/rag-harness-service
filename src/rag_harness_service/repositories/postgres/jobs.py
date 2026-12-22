"""PostgresJobRepository: durable ingest jobs with a per-tenant atomic cap and a DB-clock lease.

Every tenant-table statement runs inside tenant_tx (RLS). The only cross-tenant operation is the
stale sweep, which goes through global_tx and the SECURITY DEFINER function (created in migration
0001, redefined with a lease floor and a fixed error text in 0002).
The lease uses the database clock only (lease_at = now()), so replicas with skewed clocks agree."""

import itertools
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from psycopg.errors import UniqueViolation

from rag_harness_service.core.exceptions import (
    IngestCapacityError,
    JobNotActiveError,
    unavailable,
)
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import IngestJob, JobStatus
from rag_harness_service.repositories.base import JobRepository

if TYPE_CHECKING:
    from rag_harness_service.repositories.postgres.database import PostgresDatabase

_ACTIVE = (JobStatus.QUEUED.value, JobStatus.RUNNING.value)
_COLUMNS = (
    "job_id, tenant_id, user_id, doc_id, source_name, classification, status, error, "
    "chunk_count, created_at, updated_at, department, region, tags"
)


def _to_job(row: dict[str, Any]) -> IngestJob:
    return IngestJob(
        job_id=row["job_id"],
        tenant_id=row["tenant_id"],
        user_id=row["user_id"],
        doc_id=row["doc_id"],
        source_name=row["source_name"],
        classification=Classification(row["classification"]),
        status=JobStatus(row["status"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        error=row["error"],
        chunk_count=row["chunk_count"],
        department=row["department"],
        region=row["region"],
        tags=frozenset(row["tags"]),
    )


async def complete_active_job(cur: Any, tenant_id: str, job_id: str, chunk_count: int) -> None:
    """Complete a job inside the CALLER's transaction (the document upsert). The row is locked
    until that commit; take it last, after the document lock and rows (see ADR 0005)."""
    await cur.execute(
        "UPDATE rag.ingest_jobs SET status = %s, error = NULL, chunk_count = %s, "
        "updated_at = %s, lease_at = now() "
        "WHERE tenant_id = %s AND job_id = %s AND status = ANY(%s)",
        (
            JobStatus.COMPLETED.value,
            chunk_count,
            datetime.now(UTC),
            tenant_id,
            job_id,
            list(_ACTIVE),
        ),
    )
    if cur.rowcount == 0:
        raise JobNotActiveError("the ingest job is no longer active", details={"job_id": job_id})


class PostgresJobRepository(JobRepository):
    def __init__(self, db: "PostgresDatabase") -> None:
        self._db = db

    async def create(self, job: IngestJob, *, max_active_per_tenant: int | None = None) -> None:
        try:
            async with self._db.tenant_tx(job.tenant_id) as cur:
                # Serializes this tenant's creates: the count below then sees every committed
                # earlier create (READ COMMITTED takes a fresh snapshot per statement).
                await cur.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                    (f"jobs:{job.tenant_id}",),
                )
                await cur.execute(
                    "SELECT 1 FROM rag.ingest_jobs WHERE tenant_id = %s AND job_id = %s",
                    (job.tenant_id, job.job_id),
                )
                if await cur.fetchone() is not None:
                    raise ValueError(f"job already exists: {job.job_id}")
                if max_active_per_tenant is not None:
                    await cur.execute(
                        "SELECT count(*) AS n FROM rag.ingest_jobs "
                        "WHERE tenant_id = %s AND status = ANY(%s)",
                        (job.tenant_id, list(_ACTIVE)),
                    )
                    active = (await cur.fetchone())["n"]
                    if active >= max_active_per_tenant:
                        raise IngestCapacityError(
                            "too many ingest jobs are already active for this tenant",
                            details={"max_active": max_active_per_tenant},
                        )
                await cur.execute(
                    "INSERT INTO rag.ingest_jobs (tenant_id, job_id, user_id, doc_id, "
                    "source_name, classification, status, error, chunk_count, created_at, "
                    "updated_at, department, region, tags) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    (
                        job.tenant_id,
                        job.job_id,
                        job.user_id,
                        job.doc_id,
                        job.source_name,
                        job.classification.value,
                        job.status.value,
                        job.error,
                        job.chunk_count,
                        job.created_at,
                        job.updated_at,
                        job.department,
                        job.region,
                        sorted(job.tags),
                    ),
                )
        except UniqueViolation as exc:  # lost a race on the primary key despite the lock
            raise ValueError(f"job already exists: {job.job_id}") from exc

    async def get(self, tenant_id: str, job_id: str) -> IngestJob | None:
        async with self._db.tenant_tx(tenant_id) as cur:
            await cur.execute(
                f"SELECT {_COLUMNS} FROM rag.ingest_jobs WHERE tenant_id = %s AND job_id = %s",
                (tenant_id, job_id),
            )
            row = await cur.fetchone()
        return None if row is None else _to_job(row)

    async def update(
        self,
        tenant_id: str,
        job_id: str,
        *,
        status: JobStatus,
        error: str | None = None,
        chunk_count: int | None = None,
    ) -> IngestJob:
        async with self._db.tenant_tx(tenant_id) as cur:
            await cur.execute(
                "UPDATE rag.ingest_jobs SET status = %s, error = %s, "
                "chunk_count = COALESCE(%s, chunk_count), updated_at = %s, lease_at = now() "
                "WHERE tenant_id = %s AND job_id = %s AND (status = ANY(%s) OR status = %s) "
                f"RETURNING {_COLUMNS}",
                (
                    status.value,
                    error,
                    chunk_count,
                    datetime.now(UTC),
                    tenant_id,
                    job_id,
                    list(_ACTIVE),
                    status.value,
                ),
            )
            row = await cur.fetchone()
            if row is None:
                await cur.execute(
                    "SELECT 1 FROM rag.ingest_jobs WHERE tenant_id = %s AND job_id = %s",
                    (tenant_id, job_id),
                )
                if await cur.fetchone() is not None:
                    raise JobNotActiveError(
                        "the ingest job already finished", details={"job_id": job_id}
                    )
        if row is None:
            raise unavailable("job", job_id)
        return _to_job(row)

    async def count_active(self, tenant_id: str) -> int:
        async with self._db.tenant_tx(tenant_id) as cur:
            await cur.execute(
                "SELECT count(*) AS n FROM rag.ingest_jobs "
                "WHERE tenant_id = %s AND status = ANY(%s)",
                (tenant_id, list(_ACTIVE)),
            )
            return (await cur.fetchone())["n"]

    async def heartbeat(self, keys: Sequence[tuple[str, str]]) -> int:
        refreshed = 0
        by_tenant = itertools.groupby(sorted(set(keys)), key=lambda key: key[0])
        for tenant_id, tenant_keys in by_tenant:
            job_ids = [job_id for _, job_id in tenant_keys]
            async with self._db.tenant_tx(tenant_id) as cur:
                await cur.execute(
                    "UPDATE rag.ingest_jobs SET lease_at = now() "
                    "WHERE tenant_id = %s AND job_id = ANY(%s) AND status = ANY(%s)",
                    (tenant_id, job_ids, list(_ACTIVE)),
                )
                refreshed += cur.rowcount
        return refreshed

    async def fail_stale(self, *, lease_seconds: float) -> int:
        # The function (migration 0003) floors the lease, writes the fixed error text and deletes
        # the upload of every terminal job itself.
        async with self._db.global_tx() as cur:
            await cur.execute(
                "SELECT rag.fail_stale_ingest_jobs(%s::double precision) AS n", (lease_seconds,)
            )
            return (await cur.fetchone())["n"]

    async def claim_stale(
        self, *, lease_seconds: float, max_recoveries: int, limit: int
    ) -> list[tuple[str, str]]:
        # The function (migration 0003) floors the lease and clamps the recoveries/limit itself.
        async with self._db.global_tx() as cur:
            await cur.execute(
                "SELECT tenant_id, job_id FROM rag.claim_stale_ingest_jobs("
                "%s::double precision, %s::integer, %s::integer)",
                (lease_seconds, max_recoveries, limit),
            )
            rows = await cur.fetchall()
        return [(row["tenant_id"], row["job_id"]) for row in rows]
