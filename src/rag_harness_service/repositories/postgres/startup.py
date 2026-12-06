"""Startup verification of the database: the app role must be unprivileged, the schema migrated.

The app never migrates (rag-migrate does, under a separate owner role); it only VERIFIES. Row-level
security protects tenants only while the connecting role is subject to it, so the role checks here
are a safety control, not a nicety: a superuser, a BYPASSRLS role, a table owner or a member of the
owner role would silently read every tenant's rows. The checks never log or return conninfo."""

import logging
from typing import TYPE_CHECKING, Any, Final

from psycopg.errors import InsufficientPrivilege, UndefinedTable

from rag_harness_service.core.exceptions import ConfigurationError
from rag_harness_service.migrations.versioning import latest_version

if TYPE_CHECKING:
    from rag_harness_service.core.config import Settings
    from rag_harness_service.repositories.postgres.database import PostgresDatabase

logger = logging.getLogger(__name__)

# Table owners of both schemas matter: the checkpointer tables live in `langgraph`.
_CATALOG_SQL: Final = """
SELECT
  current_user::text AS role_name,
  r.rolsuper AS is_superuser,
  r.rolbypassrls AS bypasses_rls,
  (SELECT bool_or(pg_has_role(current_user, c.relowner, 'MEMBER'))
     FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
    WHERE n.nspname IN ('rag', 'langgraph') AND c.relkind IN ('r', 'p')) AS owns_or_inherits_owner,
  coalesce((SELECT array_agg(b.rolname::text ORDER BY b.rolname) FROM pg_roles b
            WHERE b.oid <> r.oid AND (b.rolbypassrls OR b.rolsuper)
              AND pg_has_role(current_user, b.oid, 'MEMBER')), ARRAY[]::text[])
    AS bypass_role_memberships,
  EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector') AS has_vector
FROM pg_roles r WHERE r.rolname = current_user
"""


def role_problems(catalog: dict[str, Any]) -> list[str]:
    """Pure decision over the catalog row: every reason this role must not run the service."""
    role = catalog["role_name"]
    problems: list[str] = []
    if catalog["is_superuser"]:
        problems.append(f"database role '{role}' is a superuser, which bypasses row-level security")
    if catalog["bypasses_rls"]:
        problems.append(f"database role '{role}' has BYPASSRLS, which bypasses row-level security")
    if catalog["owns_or_inherits_owner"]:
        problems.append(
            f"database role '{role}' owns the rag tables or is a member of their owner role; "
            "table owners bypass row-level security"
        )
    if catalog["bypass_role_memberships"]:
        names = ", ".join(f"'{name}'" for name in catalog["bypass_role_memberships"])
        problems.append(
            f"database role '{role}' is a member of {names}, which bypass row-level security "
            "(a NOINHERIT membership can still SET ROLE to it)"
        )
    if not catalog["has_vector"]:
        problems.append("the 'vector' extension is not installed in this database")
    return problems


async def verify_database(db: "PostgresDatabase") -> None:
    """Refuse unsafe roles and a schema that is behind; warn when it is ahead (expand/contract)."""
    async with db.global_tx() as cur:
        await cur.execute(_CATALOG_SQL)
        catalog = await cur.fetchone()
    if catalog is None:
        raise ConfigurationError("current database role not found in pg_roles")
    problems = role_problems(catalog)
    if problems:
        raise ConfigurationError(
            "refusing to start: " + "; ".join(problems) + ". Connect as the unprivileged "
            "runtime role (rag_app), never as the schema owner or a superuser."
        )

    expected = latest_version()
    try:
        async with db.global_tx() as cur:
            await cur.execute("SELECT max(version_num) AS v FROM rag.alembic_version")
            row = await cur.fetchone()
    except (UndefinedTable, InsufficientPrivilege) as exc:
        # InsufficientPrivilege: a migrator that stopped before its grants. Fail closed.
        raise ConfigurationError("database schema is not migrated: run rag-migrate") from exc
    recorded = row["v"] if row else None
    if recorded is not None and not (recorded.isascii() and recorded.isdecimal()):
        raise ConfigurationError(
            f"database schema revision {recorded!r} is not a numbered revision: run rag-migrate"
        )
    found = int(recorded) if recorded is not None else 0
    if found < expected:
        raise ConfigurationError(
            f"database schema is behind this build (found version {found}, need {expected}): "
            "run rag-migrate"
        )
    if found > expected:
        logger.warning(
            "database schema is ahead of this build (found version %s, built for %s); continuing",
            found,
            expected,
        )


async def verify_database_from_settings(settings: "Settings") -> None:
    """The same verification over a short-lived single-connection pool built from the very
    DATABASE_URL and password the checkpointer pool uses. For deployments where Postgres is used
    ONLY by the checkpointer (STORAGE_BACKEND=memory, CHECKPOINTER=postgres) and so no application
    pool exists: the checkpointer connects as the same role, so the same role checks apply."""
    from rag_harness_service.repositories.postgres.database import PostgresDatabase, build_conninfo

    if not settings.database_url:
        raise ConfigurationError("DATABASE_URL is required to verify the database")
    probe = PostgresDatabase(
        build_conninfo(settings.database_url, settings.database_password),
        min_size=1,
        max_size=1,
        timeout_s=settings.db_pool_timeout_seconds,
        statement_timeout_ms=settings.db_statement_timeout_ms,
        name="rag-verify",
    )
    await probe.open()
    try:
        await verify_database(probe)
    finally:
        await probe.close()
