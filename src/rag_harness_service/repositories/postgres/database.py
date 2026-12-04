"""Postgres pool lifecycle and THE tenant-scoping chokepoint for every Postgres repository.

tenant_tx(tenant_id) opens a transaction and sets app.tenant_id (transaction-local). Row-level
security on every tenant table compares each row's tenant_id with it: a query that forgets its
tenant predicate still cannot cross tenants, and a query outside tenant_tx sees no tenant rows.
global_tx() is ONLY for non-tenant tables (feature_flags), the SECURITY DEFINER maintenance
function and startup checks; a source-scan gate allowlists the modules that may call it."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Final

from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection, AsyncCursor
from psycopg.conninfo import make_conninfo
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool, PoolTimeout
from pydantic import SecretStr

from rag_harness_service.core.config import Settings
from rag_harness_service.core.exceptions import ConfigurationError
from rag_harness_service.core.security.identity import TENANT_ID_RE

logger = logging.getLogger(__name__)
TENANT_SETTING: Final = "app.tenant_id"
APPLICATION_NAME: Final = "rag-harness-service"


def build_conninfo(url: str, password: SecretStr | None = None, **params: str) -> str:
    """URL (+ password, + libpq params) -> conninfo string. NEVER log the result."""
    if password is not None:
        params["password"] = password.get_secret_value()
    return make_conninfo(url, **params)


async def _configure(conn: AsyncConnection) -> None:
    await register_vector_async(conn)  # autocommit connection: leaves it idle, as the pool requires


class PostgresDatabase:
    def __init__(
        self,
        conninfo: str,
        *,
        min_size: int = 1,
        max_size: int = 10,
        timeout_s: float = 10.0,
        statement_timeout_ms: int = 30_000,
        name: str = "rag-app",
    ) -> None:
        self._conninfo, self._name = conninfo, name
        self._min, self._max, self._timeout = min_size, max_size, timeout_s
        self._statement_timeout_ms = statement_timeout_ms
        self._pool: AsyncConnectionPool | None = None

    @classmethod
    def from_settings(cls, settings: Settings) -> "PostgresDatabase":
        if not settings.database_url:
            raise ConfigurationError("DATABASE_URL is required for the postgres backend")
        return cls(
            build_conninfo(settings.database_url, settings.database_password),
            min_size=settings.db_pool_min_size,
            max_size=settings.db_pool_max_size,
            timeout_s=settings.db_pool_timeout_seconds,
            statement_timeout_ms=settings.db_statement_timeout_ms,
        )

    async def open(self) -> None:
        if self._pool is not None:
            raise RuntimeError("database already open")
        pool = AsyncConnectionPool(
            self._conninfo,
            min_size=self._min,
            max_size=self._max,
            timeout=self._timeout,
            name=self._name,
            open=False,
            configure=_configure,
            check=AsyncConnectionPool.check_connection,
            kwargs={
                "autocommit": True,
                "application_name": APPLICATION_NAME,
                "options": f"-c statement_timeout={self._statement_timeout_ms}",
            },
        )
        try:
            await pool.open(wait=True, timeout=self._timeout)
        except PoolTimeout as exc:
            await pool.close()
            raise ConfigurationError(
                f"could not connect to Postgres (pool {self._name}) within {self._timeout}s"
            ) from exc
        self._pool = pool

    async def close(self) -> None:
        if self._pool is not None:
            pool, self._pool = self._pool, None
            await pool.close()

    @property
    def pool(self) -> AsyncConnectionPool:
        if self._pool is None:
            raise RuntimeError("database is not open (the app lifespan opens it)")
        return self._pool

    @asynccontextmanager
    async def tenant_tx(self, tenant_id: str) -> AsyncIterator[AsyncCursor[DictRow]]:
        if not TENANT_ID_RE.fullmatch(tenant_id):
            raise ValueError("invalid tenant_id")
        async with (
            self.pool.connection() as conn,
            conn.transaction(),
            conn.cursor(row_factory=dict_row) as cur,
        ):
            await cur.execute("SELECT set_config(%s, %s, true)", (TENANT_SETTING, tenant_id))
            yield cur

    @asynccontextmanager
    async def global_tx(self) -> AsyncIterator[AsyncCursor[DictRow]]:
        async with (
            self.pool.connection() as conn,
            conn.transaction(),
            conn.cursor(row_factory=dict_row) as cur,
        ):
            yield cur

    async def ping(self, *, timeout_s: float = 2.0) -> bool:
        try:
            async with asyncio.timeout(timeout_s), self.pool.connection(timeout=timeout_s) as conn:
                await conn.execute("SELECT 1")
            return True
        except Exception:
            logger.warning("database ping failed", exc_info=True)
            return False
