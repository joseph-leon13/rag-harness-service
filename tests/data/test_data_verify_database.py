"""verify_database decision logic over faked catalog rows (no database).

The role cases superuser / BYPASSRLS / member-of-owner cannot be created with the test database's
privileges (the owner role has no CREATEROLE), so their DECISION is tested here against a fake
connection; the real-owner refusal and the schema-version cases run for real in
tests/pg/test_pg_app_lifecycle.py."""

import logging
from contextlib import asynccontextmanager
from typing import Any

import pytest
from psycopg.errors import InsufficientPrivilege, UndefinedTable

from rag_harness_service.core.exceptions import ConfigurationError
from rag_harness_service.repositories.postgres import startup
from rag_harness_service.repositories.postgres.startup import role_problems, verify_database

SAFE_ROLE: dict[str, Any] = {
    "role_name": "rag_app",
    "is_superuser": False,
    "bypasses_rls": False,
    "owns_or_inherits_owner": False,
    "bypass_role_memberships": [],
    "has_vector": True,
}


class FakeCursor:
    def __init__(self, catalog: dict[str, Any] | None, version: Any) -> None:
        self._catalog, self._version, self._last = catalog, version, ""

    async def execute(self, query: str) -> None:
        self._last = query
        if "alembic_version" in query and isinstance(self._version, Exception):
            raise self._version

    async def fetchone(self) -> dict[str, Any] | None:
        if "alembic_version" in self._last:
            return {"v": self._version}
        return self._catalog


class FakeDatabase:
    def __init__(self, catalog: dict[str, Any] | None = None, version: Any = "0001") -> None:
        self._cursor = FakeCursor(SAFE_ROLE if catalog is None else catalog, version)

    @asynccontextmanager
    async def global_tx(self):
        yield self._cursor


def catalog(**changes: Any) -> dict[str, Any]:
    return {**SAFE_ROLE, **changes}


@pytest.mark.parametrize(
    ("changes", "needle"),
    [
        ({"is_superuser": True}, "superuser"),
        ({"bypasses_rls": True}, "BYPASSRLS"),
        ({"owns_or_inherits_owner": True}, "owner"),
        ({"bypass_role_memberships": ["rag_admin"]}, "'rag_admin'"),
        ({"bypass_role_memberships": ["a_super", "b_bypass"]}, "'a_super', 'b_bypass'"),
        ({"has_vector": False}, "vector"),
    ],
)
async def test_each_unsafe_condition_is_refused_with_its_reason(
    changes: dict[str, Any], needle: str
) -> None:
    with pytest.raises(ConfigurationError, match=needle):
        await verify_database(FakeDatabase(catalog(**changes)))


async def test_every_problem_is_reported_at_once_and_the_reason_is_row_level_security() -> None:
    row = catalog(is_superuser=True, bypasses_rls=True, owns_or_inherits_owner=True)

    with pytest.raises(ConfigurationError) as raised:
        await verify_database(FakeDatabase(row))

    message = raised.value.message
    assert "superuser" in message and "BYPASSRLS" in message and "owner" in message
    assert "row-level security" in message
    assert len(role_problems(row)) == 3


def test_the_catalog_query_uses_member_not_usage_and_lists_every_bypass_membership() -> None:
    """USAGE follows only INHERITed privileges, so a NOINHERIT membership (which can still SET ROLE
    to the owner) slipped through; MEMBER sees every membership. The bypass-role check covers any
    role with BYPASSRLS or SUPERUSER, not only the table owner."""
    sql = startup._CATALOG_SQL
    assert "'USAGE'" not in sql
    assert sql.count("'MEMBER'") == 2
    assert "b.rolbypassrls OR b.rolsuper" in sql
    assert "AS bypass_role_memberships" in sql


def test_a_null_owner_check_means_no_tables_yet_and_is_not_a_role_problem() -> None:
    # bool_or over zero rows is NULL: an unmigrated database is reported by the version check.
    assert role_problems(catalog(owns_or_inherits_owner=None)) == []


async def test_a_safe_role_on_the_current_schema_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(startup, "latest_version", lambda: 1)

    await verify_database(FakeDatabase(version="0001"))


async def test_a_missing_catalog_row_is_refused() -> None:
    db = FakeDatabase()
    db._cursor._catalog = None

    with pytest.raises(ConfigurationError, match="not found"):
        await verify_database(db)


@pytest.mark.parametrize("version", [None, "0000"])
async def test_an_empty_ledger_is_behind(version: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(startup, "latest_version", lambda: 1)

    with pytest.raises(ConfigurationError, match="rag-migrate"):
        await verify_database(FakeDatabase(version=version))


async def test_a_missing_ledger_table_says_to_run_the_migrator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(startup, "latest_version", lambda: 1)

    with pytest.raises(ConfigurationError, match="rag-migrate"):
        await verify_database(FakeDatabase(version=UndefinedTable("no ledger")))


async def test_schema_behind_is_refused_and_ahead_only_warns(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(startup, "latest_version", lambda: 3)
    with pytest.raises(ConfigurationError, match="behind.*found version 2, need 3"):
        await verify_database(FakeDatabase(version="0002"))

    monkeypatch.setattr(startup, "latest_version", lambda: 1)
    with caplog.at_level(logging.WARNING, logger=startup.logger.name):
        await verify_database(FakeDatabase(version="0002"))
    assert "ahead of this build" in caplog.text


@pytest.mark.parametrize("revision", ["abc123", "", "0x1", "2a", "-1", "1_0", "\u0661"])
async def test_a_non_numeric_recorded_revision_says_to_run_the_migrator(
    revision: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(startup, "latest_version", lambda: 1)

    with pytest.raises(ConfigurationError, match="not a numbered revision.*rag-migrate"):
        await verify_database(FakeDatabase(version=revision))


async def test_a_version_table_the_app_role_cannot_read_says_to_run_the_migrator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A migrator that stopped before its grants must fail closed, in the same message family."""
    monkeypatch.setattr(startup, "latest_version", lambda: 1)

    with pytest.raises(ConfigurationError, match="not migrated.*rag-migrate"):
        await verify_database(FakeDatabase(version=InsufficientPrivilege("denied")))
