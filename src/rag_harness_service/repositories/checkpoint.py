"""Checkpointer factories: in-memory, and the Postgres one (slice C)."""

import asyncio
import logging
import re
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Final

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg.errors import UndefinedTable
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool, PoolTimeout

from rag_harness_service.core.config import CheckpointerKind, Settings
from rag_harness_service.core.exceptions import ConfigurationError
from rag_harness_service.repositories.base import CheckpointerFactory
from rag_harness_service.repositories.postgres.database import APPLICATION_NAME, build_conninfo

logger = logging.getLogger(__name__)
CHECKPOINT_SCHEMA: Final = "langgraph"
POOL_NAME: Final = "rag-checkpoints"
_SCHEMA_RE: Final = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


class InMemoryCheckpointerFactory(CheckpointerFactory):
    def open(self) -> AbstractAsyncContextManager[BaseCheckpointSaver]:
        return self._open()

    @asynccontextmanager
    async def _open(self) -> AsyncIterator[BaseCheckpointSaver]:
        yield InMemorySaver()


class PostgresCheckpointerFactory(CheckpointerFactory):
    """AsyncPostgresSaver on its OWN pool (it needs dict_row, autocommit, prepare_threshold=0 and
    search_path=langgraph, none of which the app pool uses).

    open() must run inside the lifespan: the pool and the saver bind to the running loop. The
    saver NEVER runs setup() here (the app role has no CREATE; rag-migrate owns the schema); open()
    only verifies the checkpointer migration version: refuses when behind, warns when ahead."""

    def __init__(
        self,
        settings: Settings,
        *,
        schema: str = CHECKPOINT_SCHEMA,
        expected_version: int | None = None,
    ) -> None:
        if not settings.database_url:
            raise ConfigurationError("DATABASE_URL is required for the postgres checkpointer")
        if not _SCHEMA_RE.fullmatch(schema):
            raise ConfigurationError("invalid checkpointer schema name")
        self._settings = settings
        self._schema = schema
        self._pool: AsyncConnectionPool | None = None  # set while open() is active
        self._expected_version = (
            expected_version
            if expected_version is not None
            else len(AsyncPostgresSaver.MIGRATIONS) - 1
        )

    def open(self) -> AbstractAsyncContextManager[BaseCheckpointSaver]:
        return self._open()

    async def ping(self, *, timeout_s: float = 2.0) -> bool:
        """The checkpointer pool answers a trivial query. Never raises, never returns detail."""
        pool = self._pool
        if pool is None:
            return False
        try:
            async with asyncio.timeout(timeout_s), pool.connection(timeout=timeout_s) as conn:
                await conn.execute("SELECT 1")
            return True
        except Exception:
            logger.warning("checkpointer ping failed", exc_info=True)
            return False

    def _build_pool(self) -> AsyncConnectionPool:
        settings = self._settings
        assert settings.database_url is not None
        return AsyncConnectionPool(
            build_conninfo(settings.database_url, settings.database_password),
            min_size=settings.checkpoint_pool_min_size,
            max_size=settings.checkpoint_pool_max_size,
            timeout=settings.db_pool_timeout_seconds,
            name=POOL_NAME,
            open=False,
            check=AsyncConnectionPool.check_connection,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
                "application_name": f"{APPLICATION_NAME}-checkpoints",
                "options": (
                    f"-c search_path={self._schema} "
                    f"-c statement_timeout={settings.db_statement_timeout_ms}"
                ),
            },
        )

    async def _verify_version(self, pool: AsyncConnectionPool) -> None:
        try:
            async with pool.connection() as conn:
                cursor = await conn.execute("SELECT max(v) AS v FROM checkpoint_migrations")
                row = await cursor.fetchone()
        except UndefinedTable as exc:
            raise ConfigurationError("checkpointer schema not migrated: run rag-migrate") from exc
        found = row["v"] if row else None
        if found is None or found < self._expected_version:
            raise ConfigurationError(
                f"checkpointer schema not migrated: run rag-migrate "
                f"(found version {found}, need {self._expected_version})"
            )
        if found > self._expected_version:
            logger.warning(
                "checkpointer schema is ahead of this build (found %s, built for %s); continuing",
                found,
                self._expected_version,
            )

    @asynccontextmanager
    async def _open(self) -> AsyncIterator[BaseCheckpointSaver]:
        pool = self._build_pool()
        try:
            await pool.open(wait=True, timeout=self._settings.db_pool_timeout_seconds)
        except PoolTimeout as exc:
            await pool.close()
            raise ConfigurationError(
                f"could not connect to Postgres (pool {POOL_NAME}) "
                f"within {self._settings.db_pool_timeout_seconds}s"
            ) from exc
        try:
            await self._verify_version(pool)
            self._pool = pool
            yield AsyncPostgresSaver(pool, serde=build_strict_serde())  # type: ignore[arg-type]
        finally:
            self._pool = None
            await pool.close()


def build_strict_serde() -> JsonPlusSerializer:
    """Explicit strict mode (allowed_msgpack_modules=None): independent of the import-time
    LANGGRAPH_STRICT_MSGPACK variable. Strict mode blocks non-allowlisted types SILENTLY (a log
    record, then the raw payload), so tests gate on that log."""
    return JsonPlusSerializer(allowed_msgpack_modules=None)


def build_checkpointer_factory(settings: Settings) -> CheckpointerFactory:
    if settings.checkpointer is CheckpointerKind.MEMORY:
        return InMemoryCheckpointerFactory()
    if settings.checkpointer is CheckpointerKind.POSTGRES:
        return PostgresCheckpointerFactory(settings)
    raise ConfigurationError(f"unknown checkpointer '{settings.checkpointer.value}'")
