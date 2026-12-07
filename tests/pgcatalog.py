"""Catalog snapshot of the rag/langgraph schemas: the instrument behind the schema golden.

`snapshot(conn)` reads the PostgreSQL system catalogs (through the same deparse functions pg_dump
uses) and returns plain, fully sorted, JSON-able data, so two builds of the schema are equal
exactly when `==` says so, and `diff_snapshots` names the first differences by path.

What is recorded: schema `rag` in full (relations, columns, constraints, indexes, policies,
sequences, functions with their exact bodies, owners and expanded ACLs); schema `langgraph` at the
level this project owns (the schema object, plus per relation only kind, owner and ACL: the library
owns its columns and indexes). What is not: OIDs and attnums, row data, statistics, sequence
values, extension versions, and the two migration ledgers (`schema_migrations`,
`alembic_version`), which differ by design between the old runner and Alembic.
"""

import json
from typing import Any, Final

import psycopg
from psycopg.pq import TransactionStatus
from psycopg.rows import dict_row

from tests.pgtest import assert_safe_test_url

OWNED_SCHEMAS: Final = ("rag", "langgraph")
FULL_SCHEMA: Final = "rag"
LEDGER_RELATIONS: Final = frozenset({"schema_migrations", "alembic_version"})

# Expanded ACL: sorted `grantee:PRIVILEGE[ WITH GRANT OPTION]` strings; grantee 0 is PUBLIC. A NULL
# ACL means the object's default privileges; acldefault() spells them out so both forms compare.
_ACL = """
  SELECT coalesce(json_agg(entry ORDER BY entry), '[]'::json)
  FROM (
    SELECT (CASE WHEN a.grantee = 0 THEN 'PUBLIC' ELSE a.grantee::regrole::text END)
           || ':' || a.privilege_type
           || CASE WHEN a.is_grantable THEN ' WITH GRANT OPTION' ELSE '' END AS entry
    FROM aclexplode(coalesce({acl}, acldefault({kind}, {owner}))) a
  ) x
"""


def _acl(acl: str, kind: str, owner: str) -> str:
    return f"({_ACL.format(acl=acl, kind=kind, owner=owner)})"


_SCHEMA_SQL = f"""
SELECT n.nspname AS name, n.nspowner::regrole::text AS owner,
       {_acl("n.nspacl", "'n'", "n.nspowner")} AS acl
FROM pg_namespace n WHERE n.nspname = ANY(%s) ORDER BY 1
"""

_RELATION_ACL_KIND = "(CASE WHEN c.relkind = 'S' THEN 's' ELSE 'r' END)::\"char\""

_RELATION_SQL = f"""
SELECT c.oid, n.nspname AS schema, c.relname AS name, c.relkind AS kind,
       c.relowner::regrole::text AS owner, c.relpersistence AS persistence,
       c.relrowsecurity AS rls, c.relforcerowsecurity AS force_rls, c.reloptions AS options,
       {_acl("c.relacl", _RELATION_ACL_KIND, "c.relowner")} AS acl
FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE n.nspname = ANY(%s) AND c.relkind IN ('r', 'p', 'S', 'v', 'm', 'f')
  AND c.relname <> ALL(%s)
ORDER BY 2, 3
"""

_COLUMN_SQL = """
SELECT a.attname AS name, format_type(a.atttypid, a.atttypmod) AS type, a.attnotnull AS not_null,
       a.attidentity AS identity, a.attgenerated AS generated,
       pg_get_expr(d.adbin, d.adrelid) AS "default",
       CASE WHEN a.attcollation <> t.typcollation
            THEN (SELECT collname FROM pg_collation WHERE oid = a.attcollation) END AS collation
FROM pg_attribute a
JOIN pg_type t ON t.oid = a.atttypid
LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum
WHERE a.attrelid = %s AND a.attnum > 0 AND NOT a.attisdropped
ORDER BY a.attnum
"""

# Column-level grants (GRANT UPDATE (col) ...): only columns that carry an explicit ACL appear, so
# a column privilege cannot slip past the table-level ACL comparison.
_COLUMN_ACL_SQL = """
SELECT a.attname AS name,
       (SELECT coalesce(json_agg(entry ORDER BY entry), '[]'::json) FROM (
          SELECT (CASE WHEN x.grantee = 0 THEN 'PUBLIC' ELSE x.grantee::regrole::text END)
                 || ':' || x.privilege_type
                 || CASE WHEN x.is_grantable THEN ' WITH GRANT OPTION' ELSE '' END AS entry
          FROM aclexplode(a.attacl) x) e) AS acl
FROM pg_attribute a
WHERE a.attrelid = %s AND a.attnum > 0 AND NOT a.attisdropped AND a.attacl IS NOT NULL
ORDER BY a.attname
"""

_CONSTRAINT_SQL = """
SELECT conname AS name, contype AS type, pg_get_constraintdef(oid, true) AS definition,
       condeferrable AS deferrable, condeferred AS deferred, convalidated AS validated
FROM pg_constraint WHERE conrelid = %s ORDER BY conname
"""

_INDEX_SQL = """
SELECT ic.relname AS name, pg_get_indexdef(i.indexrelid) AS definition,
       i.indisunique AS "unique", i.indisprimary AS "primary", i.indisvalid AS valid
FROM pg_index i JOIN pg_class ic ON ic.oid = i.indexrelid
WHERE i.indrelid = %s ORDER BY ic.relname
"""

_POLICY_SQL = """
SELECT p.polname AS name, p.polpermissive AS permissive, p.polcmd AS command,
       CASE WHEN p.polroles = '{0}'::oid[] THEN ARRAY['PUBLIC']
            ELSE ARRAY(SELECT rolname::text FROM pg_roles WHERE oid = ANY(p.polroles)
                       ORDER BY rolname) END AS roles,
       pg_get_expr(p.polqual, p.polrelid) AS using_expr,
       pg_get_expr(p.polwithcheck, p.polrelid) AS check_expr
FROM pg_policy p WHERE p.polrelid = %s ORDER BY p.polname
"""

_SEQUENCE_SQL = """
SELECT format_type(s.seqtypid, NULL) AS type, s.seqstart AS start, s.seqincrement AS increment,
       s.seqmax AS max, s.seqmin AS min, s.seqcache AS cache, s.seqcycle AS cycle,
       (SELECT cc.relname || '.' || a.attname || ' (' || d.deptype::text || ')'
        FROM pg_depend d
        JOIN pg_class cc ON cc.oid = d.refobjid
        JOIN pg_attribute a ON a.attrelid = d.refobjid AND a.attnum = d.refobjsubid
        WHERE d.classid = 'pg_class'::regclass AND d.refclassid = 'pg_class'::regclass
          AND d.objid = s.seqrelid AND d.deptype IN ('a', 'i')) AS owned_by
FROM pg_sequence s WHERE s.seqrelid = %s
"""

_FUNCTION_SQL = f"""
SELECT p.proname || '(' || pg_get_function_identity_arguments(p.oid) || ')' AS name,
       pg_get_function_result(p.oid) AS result, l.lanname AS language,
       p.prosecdef AS security_definer, p.provolatile AS volatility, p.proisstrict AS strict,
       p.proleakproof AS leakproof, p.proparallel AS parallel, p.proconfig AS config,
       p.proowner::regrole::text AS owner, {_acl("p.proacl", "'f'", "p.proowner")} AS acl,
       p.prosrc AS source
FROM pg_proc p JOIN pg_language l ON l.oid = p.prolang
JOIN pg_namespace n ON n.oid = p.pronamespace
WHERE n.nspname = %s ORDER BY 1
"""

_DEFAULT_ACL_SQL = """
SELECT d.defaclrole::regrole::text AS role, coalesce(n.nspname, '') AS schema,
       d.defaclobjtype AS object_type, d.defaclacl::text AS acl
FROM pg_default_acl d LEFT JOIN pg_namespace n ON n.oid = d.defaclnamespace
WHERE d.defaclnamespace = 0 OR n.nspname = ANY(%s) ORDER BY 1, 2, 3
"""


def _relation(cur: psycopg.Cursor[dict[str, Any]], row: dict[str, Any], full: bool) -> dict:
    record: dict[str, Any] = {
        "kind": row["kind"],
        "owner": row["owner"],
        "acl": row["acl"],
    }
    if not full:
        return record
    record |= {
        "persistence": row["persistence"],
        "rls": row["rls"],
        "force_rls": row["force_rls"],
        "options": sorted(row["options"] or []),
    }
    oid = row["oid"]
    if row["kind"] == "S":
        record["sequence"] = cur.execute(_SEQUENCE_SQL, (oid,)).fetchone()
        return record
    columns = cur.execute(_COLUMN_SQL, (oid,)).fetchall()
    record["columns"] = [{"position": i, **column} for i, column in enumerate(columns, start=1)]
    record["column_acl"] = {r["name"]: r["acl"] for r in cur.execute(_COLUMN_ACL_SQL, (oid,))}
    record["constraints"] = {r.pop("name"): r for r in cur.execute(_CONSTRAINT_SQL, (oid,))}
    record["indexes"] = {r.pop("name"): r for r in cur.execute(_INDEX_SQL, (oid,))}
    record["policies"] = {r.pop("name"): r for r in cur.execute(_POLICY_SQL, (oid,))}
    return record


def _schema_section(cur: psycopg.Cursor[dict[str, Any]], schema: dict, full: bool) -> dict:
    name = schema["name"]
    relations = cur.execute(_RELATION_SQL, ([name], sorted(LEDGER_RELATIONS))).fetchall()
    section: dict[str, Any] = {
        "schema": {"owner": schema["owner"], "acl": schema["acl"]},
        "relations": {row["name"]: _relation(cur, row, full) for row in relations},
    }
    if full:
        section["functions"] = {r.pop("name"): r for r in cur.execute(_FUNCTION_SQL, (name,))}
    return section


def snapshot(conn: psycopg.Connection) -> dict[str, Any]:
    """Return the catalog snapshot. The connection should be idle (it is read-only for the call)."""
    was_idle = conn.info.transaction_status == TransactionStatus.IDLE
    with conn.transaction(), conn.cursor(row_factory=dict_row) as cur:
        if was_idle:  # inside someone else's transaction it is too late to set the mode
            cur.execute("SET TRANSACTION READ ONLY")
        cur.execute("SET LOCAL search_path = pg_catalog")
        version = cur.execute("SELECT current_setting('server_version_num')::int").fetchone()
        assert version is not None
        schemas = {r["name"]: r for r in cur.execute(_SCHEMA_SQL, (list(OWNED_SCHEMAS),))}
        result: dict[str, Any] = {
            "server_major": version["current_setting"] // 10000,
            "extensions": sorted(
                r["extname"] for r in cur.execute("SELECT extname FROM pg_extension")
            ),
        }
        for name in OWNED_SCHEMAS:
            if name in schemas:
                result[name] = _schema_section(cur, schemas[name], full=name == FULL_SCHEMA)
        result["default_acl"] = cur.execute(_DEFAULT_ACL_SQL, (list(OWNED_SCHEMAS),)).fetchall()
    return json.loads(json.dumps(result))  # one canonical JSON-able form (lists, no tuples)


STRUCTURAL_PARTS: Final = (
    "kind",
    "persistence",
    "options",
    "columns",
    "constraints",
    "indexes",
    "sequence",
)


def snapshot_structure(conn: psycopg.Connection, schema: str) -> dict[str, Any]:
    """The structural subset of one schema: per relation its kind, persistence (UNLOGGED), storage
    options, columns, constraints, indexes and sequence settings (no owners, ACLs, RLS,
    policies or functions).

    Runs inside the caller's transaction, so it can read a scratch schema built and not yet
    committed on the same session (the drift test compares `metadata.create_all` output with the
    migrated schema this way). Deparsed text is schema-qualified; the caller maps the scratch
    schema name back."""
    with conn.transaction(), conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SET LOCAL search_path = pg_catalog")
        rows = cur.execute(_RELATION_SQL, ([schema], sorted(LEDGER_RELATIONS))).fetchall()
        relations = {row["name"]: _relation(cur, row, full=True) for row in rows}
    structure = {
        name: {part: record[part] for part in STRUCTURAL_PARTS if part in record}
        for name, record in relations.items()
    }
    return json.loads(json.dumps(structure))


def diff_snapshots(expected: Any, actual: Any, path: str = "") -> list[str]:
    """One line per difference, named by path (`rag.chunks.constraints.x: expected .., got ..`)."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        lines: list[str] = []
        for key in sorted(expected.keys() | actual.keys()):
            child = f"{path}.{key}" if path else str(key)
            if key not in actual:
                lines.append(f"{child}: expected {expected[key]!r}, missing")
            elif key not in expected:
                lines.append(f"{child}: unexpected {actual[key]!r}")
            else:
                lines.extend(diff_snapshots(expected[key], actual[key], child))
        return lines
    if isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        lines = []
        for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
            lines.extend(diff_snapshots(left, right, f"{path}[{index}]"))
        return lines
    return [] if expected == actual else [f"{path}: expected {expected!r}, got {actual!r}"]


def drop_owned_schemas(admin_url: str) -> None:
    """Drop schemas rag and langgraph with everything in them (a *_test database only)."""
    assert_safe_test_url(admin_url)
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute("DROP SCHEMA IF EXISTS rag, langgraph CASCADE")
