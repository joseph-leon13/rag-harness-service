"""PostgresBlobStore: the stored upload bytes, tenant-scoped by RLS, one row per job.

The bytes and the submitter snapshot live in `rag.ingest_uploads` (migration 0003). Every statement
runs inside tenant_tx, so RLS can only ever see the connecting tenant's rows. roles are stored as a
SORTED list for a stable round-trip (frozenset has no order).
"""

from typing import TYPE_CHECKING, Any

from psycopg.errors import ForeignKeyViolation, UniqueViolation

from rag_harness_service.core.exceptions import JobNotFoundError
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import StoredUpload
from rag_harness_service.repositories.base import BlobStore

if TYPE_CHECKING:
    from rag_harness_service.repositories.postgres.database import PostgresDatabase

_COLUMNS = (
    "tenant_id, job_id, content, content_type, content_sha256, submitter_clearance, "
    "submitter_roles, recovery_count, department, region, tags"
)


def _to_upload(row: dict[str, Any]) -> StoredUpload:
    return StoredUpload(
        tenant_id=row["tenant_id"],
        job_id=row["job_id"],
        content=row["content"],
        content_type=row["content_type"],
        content_sha256=row["content_sha256"],
        submitter_clearance=Classification(row["submitter_clearance"]),
        submitter_roles=frozenset(row["submitter_roles"]),
        recovery_count=row["recovery_count"],
        department=row["department"],
        region=row["region"],
        tags=frozenset(row["tags"]),
    )


class PostgresBlobStore(BlobStore):
    def __init__(self, db: "PostgresDatabase") -> None:
        self._db = db

    async def put(self, upload: StoredUpload) -> None:
        try:
            async with self._db.tenant_tx(upload.tenant_id) as cur:
                await cur.execute(
                    "INSERT INTO rag.ingest_uploads (tenant_id, job_id, content, content_type, "
                    "content_sha256, submitter_clearance, submitter_roles, recovery_count, "
                    "department, region, tags) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    (
                        upload.tenant_id,
                        upload.job_id,
                        upload.content,
                        upload.content_type,
                        upload.content_sha256,
                        upload.submitter_clearance.value,
                        sorted(upload.submitter_roles),
                        upload.recovery_count,
                        upload.department,
                        upload.region,
                        sorted(upload.tags),
                    ),
                )
        except UniqueViolation as exc:
            raise ValueError(f"upload already exists: {upload.job_id}") from exc
        except ForeignKeyViolation as exc:
            raise JobNotFoundError("job not found", details={"job_id": upload.job_id}) from exc

    async def get(self, tenant_id: str, job_id: str) -> StoredUpload | None:
        async with self._db.tenant_tx(tenant_id) as cur:
            await cur.execute(
                f"SELECT {_COLUMNS} FROM rag.ingest_uploads WHERE tenant_id = %s AND job_id = %s",
                (tenant_id, job_id),
            )
            row = await cur.fetchone()
        return None if row is None else _to_upload(row)

    async def delete(self, tenant_id: str, job_id: str) -> bool:
        async with self._db.tenant_tx(tenant_id) as cur:
            await cur.execute(
                "DELETE FROM rag.ingest_uploads WHERE tenant_id = %s AND job_id = %s",
                (tenant_id, job_id),
            )
            return cur.rowcount > 0
