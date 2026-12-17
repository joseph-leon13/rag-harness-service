"""Bypass gate for the Postgres read path: ONE module builds every caller-facing read.

`repositories/postgres/visible.py` is the only module that selects from `rag.documents`,
`rag.chunks` or the posting tables on behalf of a caller, and every statement there carries the
visibility scope's fragment (the `{scope}` slot). The gate is a pure function over a root
directory, so the same code judges the real tree and the deliberately broken trees built in
`tmp_path`. It is a tripwire, not a proof: it reads SQL text, so a statement assembled from
runtime strings escapes it, which is why the parity suite (tests/contract) exists beside it.

No database is needed.
"""

import ast
import re
from pathlib import Path

import pytest

from rag_harness_service import repositories

PACKAGE_ROOT = Path(repositories.__file__).resolve().parents[1]
POSTGRES_DIR = Path("repositories") / "postgres"
VISIBLE = "visible.py"
SCOPE_SLOT = "{scope}"
REQUIRED_IN_VISIBLE = ("STALE_EMBEDDINGS_SQL", "STALE_ANALYZER_SQL")

# Statements outside visible.py that read a protected table by design, each with its reason. A row
# that no longer matches a statement fails the gate (a stale allowlist is a hole waiting).
UNSCOPED_READS = {
    (
        "vector.py",
        "_SELECT_DOCUMENT",
    ): "the write path must see a hidden existing row; get_document_unscoped",
    ("vector.py", "_COUNT_CHUNKS"): "a tenant-wide chunk count for operations",
    ("lexical.py", "_DOCUMENT_IDS_SQL"): "eval/maintenance listing, an existence oracle by design",
}

_PROTECTED = r'"?rag"?\."?(?:documents|chunks|chunk_terms|chunk_identifiers|chunk_parents)\b"?'
# FROM / JOIN (optionally ONLY) or a comma join: `FROM rag.traces t, rag.documents d`.
_READ = re.compile(rf"(?:\b(?:FROM|JOIN)\s+(?:ONLY\s+)?|,\s*){_PROTECTED}", re.IGNORECASE)
_DELETE = re.compile(rf"\bDELETE\s+FROM\s+{_PROTECTED}", re.IGNORECASE)


def reads_protected_table(sql: str) -> bool:
    return _READ.search(_DELETE.sub("", sql)) is not None


def resolve(node: ast.AST, names: dict[str, ast.AST], seen: frozenset[str] = frozenset()) -> str:
    """The text of a string expression built from literals, f-string literals and other
    module-level names joined with `+`; anything else contributes nothing."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(resolve(part, names, seen) for part in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return resolve(node.left, names, seen) + resolve(node.right, names, seen)
    if isinstance(node, ast.Name) and node.id in names and node.id not in seen:
        return resolve(names[node.id], names, seen | {node.id})
    return ""


def module_statements(tree: ast.Module) -> tuple[dict[str, str], list[tuple[int, str]]]:
    """(module-level name -> resolved text, inline string literals as (line, text)). Docstrings are
    prose, not statements, and are skipped."""
    names: dict[str, ast.AST] = {}
    inside_assignment: set[int] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                names[target.id] = node.value
                inside_assignment.update(id(child) for child in ast.walk(node.value))
    docstrings = {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }
    inline = [
        (node.lineno, node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in inside_assignment
        and id(node) not in docstrings
    ]
    return {name: resolve(value, names) for name, value in names.items()}, inline


def read_path_problems(
    root: Path, unscoped: dict[tuple[str, str], str] = UNSCOPED_READS
) -> list[str]:
    problems: list[str] = []
    directory = root / POSTGRES_DIR
    files = sorted(directory.glob("*.py"))
    parsed = {path.name: module_statements(ast.parse(path.read_text("utf-8"))) for path in files}
    for filename, (named, inline) in parsed.items():
        statements = [(name, text) for name, text in named.items()]
        statements += [(f"<inline string at line {line}>", text) for line, text in inline]
        for name, text in statements:
            if not reads_protected_table(text):
                continue
            if filename == VISIBLE:
                if SCOPE_SLOT not in text:
                    problems.append(
                        f"{filename}: {name} reads a protected table without {SCOPE_SLOT}"
                    )
            elif (filename, name) not in unscoped:
                problems.append(
                    f"{filename}: {name} reads a protected table outside {VISIBLE} "
                    "(build it there from the visibility scope)"
                )
    if VISIBLE not in parsed:
        problems.append(f"{VISIBLE} is missing")
    for name in REQUIRED_IN_VISIBLE:
        text = parsed.get(VISIBLE, ({}, []))[0].get(name, "")
        if not reads_protected_table(text):
            problems.append(f"{VISIBLE}: {name} (the stale count) must be defined here")
    for filename, name in unscoped:
        text = parsed.get(filename, ({}, []))[0].get(name, "")
        if not reads_protected_table(text):
            problems.append(f"{filename}: allowlist row {name} matches no protected read")
    return problems


def write_tree(root: Path, files: dict[str, str]) -> Path:
    directory = root / POSTGRES_DIR
    directory.mkdir(parents=True)
    for name, source in files.items():
        (directory / name).write_text(source, encoding="utf-8")
    return root


SCOPED_STATEMENT = (
    'SQL = "SELECT c.doc_id FROM rag.chunks c JOIN rag.documents d ON d.doc_id = c.doc_id '
    'WHERE c.tenant_id = %(tenant)s AND {scope}"\n'
)
GOOD_VISIBLE = (
    "_CTE = 'WITH v AS (SELECT c.doc_id FROM rag.chunks c "
    "JOIN rag.documents d ON d.doc_id = c.doc_id WHERE {scope})'\n"
    "SEARCH = _CTE + ' SELECT * FROM v JOIN rag.chunks c ON c.doc_id = v.doc_id'\n"
    "STALE_EMBEDDINGS_SQL = 'SELECT count(*) FROM rag.chunks c "
    "JOIN rag.documents d ON d.doc_id = c.doc_id WHERE {scope}'\n"
    "STALE_ANALYZER_SQL = 'SELECT count(*) FROM rag.chunks c "
    "JOIN rag.documents d ON d.doc_id = c.doc_id WHERE {scope}'\n"
)
GOOD_FILES = {
    VISIBLE: GOOD_VISIBLE,
    "vector.py": (
        '_SELECT_DOCUMENT = "SELECT doc_id FROM rag.documents WHERE tenant_id = %s"\n'
        '_COUNT_CHUNKS = "SELECT count(*) AS n FROM rag.chunks WHERE tenant_id = %s"\n'
        'DELETE_CHUNKS = "DELETE FROM rag.chunks WHERE tenant_id = %s"\n'
    ),
    "lexical.py": '_DOCUMENT_IDS_SQL = "SELECT doc_id FROM rag.documents WHERE tenant_id = %s"\n',
}


def test_the_real_postgres_package_reads_protected_tables_only_through_the_visible_module() -> None:
    assert read_path_problems(PACKAGE_ROOT) == []


def test_a_conforming_tree_passes(tmp_path: Path) -> None:
    assert read_path_problems(write_tree(tmp_path, GOOD_FILES)) == []


def test_a_chunks_read_in_a_new_module_fails(tmp_path: Path) -> None:
    files = {**GOOD_FILES, "foo.py": 'Q = "SELECT text FROM rag.chunks WHERE tenant_id = %s"\n'}

    problems = read_path_problems(write_tree(tmp_path, files))

    assert any(p.startswith("foo.py: Q") for p in problems), problems


def test_a_documents_join_in_a_new_module_fails_even_with_a_scope_slot(tmp_path: Path) -> None:
    files = {**GOOD_FILES, "foo.py": SCOPED_STATEMENT}

    problems = read_path_problems(write_tree(tmp_path, files))

    assert any(p.startswith("foo.py: SQL") for p in problems), problems


def test_a_read_written_inline_in_a_function_fails(tmp_path: Path) -> None:
    source = (
        "async def peek(cur):\n"
        '    await cur.execute("SELECT * FROM rag.chunk_terms WHERE tenant_id = %s")\n'
    )
    problems = read_path_problems(write_tree(tmp_path, {**GOOD_FILES, "foo.py": source}))

    assert any("foo.py: <inline string" in p for p in problems), problems


def test_a_posting_table_read_in_the_allowlisted_module_but_unlisted_statement_fails(
    tmp_path: Path,
) -> None:
    files = {
        **GOOD_FILES,
        "vector.py": GOOD_FILES["vector.py"]
        + ('_NEW = "SELECT value FROM rag.chunk_identifiers WHERE tenant_id = %s"\n'),
    }

    problems = read_path_problems(write_tree(tmp_path, files))

    assert any(p.startswith("vector.py: _NEW") for p in problems), problems


def test_the_stale_count_moved_back_out_of_the_visible_module_fails(tmp_path: Path) -> None:
    visible = "\n".join(
        line for line in GOOD_VISIBLE.splitlines() if not line.startswith("STALE_EMBEDDINGS_SQL")
    )
    stale_elsewhere = (
        '_STALE_SQL = "SELECT count(*) FROM rag.chunks c JOIN rag.documents d '
        'ON d.doc_id = c.doc_id WHERE d.classification = ANY(%s::text[])"\n'
    )
    files = {**GOOD_FILES, VISIBLE: visible, "vector.py": GOOD_FILES["vector.py"] + stale_elsewhere}

    problems = read_path_problems(write_tree(tmp_path, files))

    assert any("vector.py: _STALE_SQL" in p for p in problems), problems
    assert any("STALE_EMBEDDINGS_SQL" in p and "must be defined here" in p for p in problems)


def test_a_documents_read_in_the_visible_module_without_the_scope_slot_fails(
    tmp_path: Path,
) -> None:
    unscoped = (
        "BY_CLASSIFICATION = 'SELECT d.doc_id FROM rag.documents d "
        "WHERE d.classification = ANY(%(allowed)s::text[])'\n"
    )
    files = {**GOOD_FILES, VISIBLE: GOOD_VISIBLE + unscoped}

    problems = read_path_problems(write_tree(tmp_path, files))

    assert problems == [f"{VISIBLE}: BY_CLASSIFICATION reads a protected table without {{scope}}"]


def test_a_statement_that_drops_the_scope_slot_from_its_cte_fails(tmp_path: Path) -> None:
    broken = GOOD_VISIBLE.replace("WHERE {scope})'", "WHERE d.tenant_id = %(tenant)s)'")

    problems = read_path_problems(write_tree(tmp_path, {**GOOD_FILES, VISIBLE: broken}))

    assert any("_CTE" in p for p in problems) and any("SEARCH" in p for p in problems), problems


def test_a_stale_allowlist_row_fails(tmp_path: Path) -> None:
    files = {**GOOD_FILES, "lexical.py": "# the listing moved away\n"}

    problems = read_path_problems(write_tree(tmp_path, files))

    assert problems == ["lexical.py: allowlist row _DOCUMENT_IDS_SQL matches no protected read"]


def test_a_missing_visible_module_fails(tmp_path: Path) -> None:
    files = {name: text for name, text in GOOD_FILES.items() if name != VISIBLE}

    problems = read_path_problems(write_tree(tmp_path, files))

    assert f"{VISIBLE} is missing" in problems


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM rag.chunks WHERE tenant_id = %s",
        "INSERT INTO rag.chunk_terms (tenant_id) VALUES (%s)",
        "UPDATE rag.documents SET classification = %s",
        "SELECT * FROM rag.traces",
    ],
)
def test_writes_and_other_tables_are_not_protected_reads(sql: str) -> None:
    assert not reads_protected_table(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1 FROM rag.documents d",
        "SELECT 1 FROM rag.traces t JOIN rag.chunks c ON true",
        "SELECT 1 FROM rag.traces t, rag.documents d",
        "SELECT 1 FROM ONLY rag.chunks",
        'SELECT 1 FROM rag."documents" d',
        'SELECT 1 FROM "rag"."chunk_terms"',
    ],
)
def test_every_spelling_of_a_protected_read_is_seen(sql: str) -> None:
    assert reads_protected_table(sql)
