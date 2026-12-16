"""The schema changes in one place: nothing under src/ outside migrations/ may issue DDL.

An AST walk (strings, f-string parts and calls, never comments or prose words) fails on a DDL
statement, a GRANT or REVOKE statement, `create_all`, `drop_all` or a `.setup(` call. The app's
repositories only read and write rows; every table, index, policy, grant and checkpointer step is
created by the migrator, so a second path that changes the schema cannot exist unnoticed.
The privilege half of this is the existing test_app_role_cannot_create_in_our_schemas.
"""

import ast
import re
from pathlib import Path

import pytest

from rag_harness_service import migrations

PACKAGE_DIR = Path(migrations.__file__).parent.parent
MIGRATIONS_DIR = Path(migrations.__file__).parent
DDL = re.compile(
    r"\b(CREATE(\s+OR\s+REPLACE)?(\s+(UNIQUE|TEMP|TEMPORARY|UNLOGGED))?|ALTER|DROP)\s+"
    r"(TABLE|INDEX|SCHEMA|POLICY|FUNCTION|EXTENSION|ROLE|SEQUENCE|TRIGGER|VIEW)\b",
    re.IGNORECASE,
)
PRIVILEGE_STATEMENT = re.compile(r"^\s*(GRANT|REVOKE)\s", re.IGNORECASE)
SCHEMA_CALLS = frozenset({"create_all", "drop_all", "setup"})
# The one other schema in the package: the eval embedding cache is a local sqlite file the runner
# creates for itself (stdlib sqlite3, import-allowlisted for this file alone). It is not the
# service's database and no role or tenant data lives in it.
SQLITE_CACHE_FILES = frozenset({"evals/embedding_cache.py"})


def ddl_violations(root: Path, exempt: Path) -> list[str]:
    """One line per violation in every .py file under `root` that is not under `exempt`."""
    found = []
    for path in sorted(root.rglob("*.py")):
        if exempt in path.parents or path.relative_to(root).as_posix() in SQLITE_CACHE_FILES:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            where = f"{path.relative_to(root)}:{getattr(node, 'lineno', 0)}"
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if DDL.search(node.value):
                    found.append(f"{where}: DDL statement text")
                if PRIVILEGE_STATEMENT.match(node.value):
                    found.append(f"{where}: GRANT/REVOKE statement text")
            elif isinstance(node, ast.Call):
                function = node.func
                name = function.attr if isinstance(function, ast.Attribute) else None
                if isinstance(function, ast.Name):
                    name = function.id
                if name in SCHEMA_CALLS:
                    found.append(f"{where}: call to {name}()")
    return found


def test_no_module_outside_migrations_issues_ddl() -> None:
    assert ddl_violations(PACKAGE_DIR, MIGRATIONS_DIR) == []


def test_the_scan_really_reads_the_package_and_the_exempt_folder_exists() -> None:
    """Guards the guard: a wrong root would make the scan pass over zero files."""
    scanned = [p for p in PACKAGE_DIR.rglob("*.py") if MIGRATIONS_DIR not in p.parents]
    assert len(scanned) > 20
    assert MIGRATIONS_DIR.is_dir()
    assert any(DDL.search(p.read_text(encoding="utf-8")) for p in MIGRATIONS_DIR.rglob("*.py"))


@pytest.mark.parametrize(
    "source",
    [
        'db.execute("CREATE TABLE t (id int)")',
        'db.execute("alter table t add column c int")',
        'db.execute("DROP INDEX i")',
        'db.execute("CREATE SCHEMA s")',
        'db.execute("CREATE POLICY p ON t USING (true)")',
        'db.execute("DROP FUNCTION f()")',
        'db.execute("CREATE OR REPLACE FUNCTION f() RETURNS int AS $$ SELECT 1 $$ LANGUAGE sql")',
        'db.execute("CREATE UNIQUE INDEX CONCURRENTLY i ON t (c)")',
        'db.execute("create temp table scratch (id int)")',
        'db.execute("CREATE EXTENSION vector")',
        'db.execute("DROP ROLE r")',
        'db.execute("ALTER SEQUENCE s RESTART")',
        'db.execute("DROP TRIGGER t ON x")',
        'db.execute("CREATE VIEW v AS SELECT 1")',
        'db.execute(f"ALTER TABLE rag.{name} ENABLE ROW LEVEL SECURITY")',
        'db.execute("GRANT SELECT ON t TO r")',
        'db.execute("  revoke all on t from r")',
        "metadata.create_all(engine)",
        "metadata.drop_all(engine)",
        "create_all(engine)",
        "saver.setup()",
    ],
)
def test_each_forbidden_form_is_reported(tmp_path: Path, source: str) -> None:
    (tmp_path / "offender.py").write_text(source + "\n", encoding="utf-8")

    found = ddl_violations(tmp_path, tmp_path / "migrations")

    assert len(found) == 1, found
    assert found[0].startswith("offender.py:1:")


def test_the_exempt_folder_and_plain_prose_are_not_reported(tmp_path: Path) -> None:
    (tmp_path / "migrations").mkdir()
    (tmp_path / "migrations" / "revision.py").write_text(
        'op.execute("CREATE TABLE t (id int)")\nop.execute("GRANT SELECT ON t TO r")\n',
        encoding="utf-8",
    )
    (tmp_path / "service.py").write_text(
        '"""Append-only for the app role (no UPDATE grant); never drop a table here."""\n'
        "# CREATE TABLE in a comment is not code\n"
        'message = "granted access to the setup page"\n',
        encoding="utf-8",
    )

    assert ddl_violations(tmp_path, tmp_path / "migrations") == []
