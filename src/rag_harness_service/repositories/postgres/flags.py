"""PostgresFlagStore: global, durable feature flags shared by every replica (slice R).

Flags are not tenant data, so this module is allowlisted to use `global_tx` (rag.feature_flags has
no row-level security). Reads go to the database every time: a toggle is visible to every replica
at once, which beats a TTL cache for a table this small."""

import logging
from typing import TYPE_CHECKING

from rag_harness_service.core.flags import FlagName, FlagStore

if TYPE_CHECKING:
    from rag_harness_service.repositories.postgres.database import PostgresDatabase

logger = logging.getLogger(__name__)


class PostgresFlagStore(FlagStore):
    def __init__(self, db: "PostgresDatabase") -> None:
        self._db = db

    async def get(self, name: FlagName) -> bool | None:
        async with self._db.global_tx() as cur:
            await cur.execute(
                "SELECT enabled FROM rag.feature_flags WHERE name = %s", (name.value,)
            )
            row = await cur.fetchone()
        return None if row is None else row["enabled"]

    async def set(self, name: FlagName, enabled: bool, *, updated_by: str | None = None) -> None:
        async with self._db.global_tx() as cur:
            await cur.execute(
                "INSERT INTO rag.feature_flags (name, enabled, updated_by, updated_at) "
                "VALUES (%s, %s, %s, now()) ON CONFLICT (name) DO UPDATE "
                "SET enabled = EXCLUDED.enabled, updated_by = EXCLUDED.updated_by, "
                "updated_at = EXCLUDED.updated_at",
                (name.value, enabled, updated_by),
            )

    async def all(self) -> dict[FlagName, bool]:
        async with self._db.global_tx() as cur:
            await cur.execute("SELECT name, enabled FROM rag.feature_flags ORDER BY name")
            rows = await cur.fetchall()
        flags: dict[FlagName, bool] = {}
        for row in rows:
            try:
                flags[FlagName(row["name"])] = row["enabled"]
            except ValueError:
                # A flag removed from the allowlist (or written by a newer build): ignore it.
                logger.warning(
                    "ignoring stored flag %r: not in the FlagName allowlist", row["name"]
                )
        return flags
