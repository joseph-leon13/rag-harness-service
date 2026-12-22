"""Static gates on the revision files (no database): ids, chain, imports, forward-only, frozen.

Each rule is a pure function over a directory, so the same code judges the real `versions/` and
the deliberately broken copies the mutation tests build in `tmp_path`.
(The revision-id and contiguity gate used to live in test_data_migration_runner.py; it moved here
so the revision rules sit in one file.)
"""

import ast
import configparser
import hashlib
import re
from pathlib import Path

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory

from rag_harness_service import migrations
from rag_harness_service.migrations.runner import alembic_config, latest_version

VERSIONS_DIR = Path(migrations.__file__).parent / "versions"
ALLOWED_IMPORT_ROOTS = frozenset({"alembic", "sqlalchemy"})
ALLOWED_IMPORT_MODULES = frozenset({"collections.abc", "typing"})
REVISION_ID = re.compile(r"\d{4}")

# sha256 of each RELEASED revision file, byte for byte. A merged revision is frozen: editing it
# fails here (and the catalog golden), so history cannot be rewritten quietly. The maintainer
# appends a revision's hash when it is released; an unreleased revision may change until then.
FROZEN = {
    "0001": "c68404bd46cf22224687c101a43e59e6423d60aae9b0e1ee9a309fc2080b84a9",
    "0002": "8e0cfb45a2e06a2d4a86f10fbdde69229e7525b933d4be97fd66ff1ca94334d2",
    "0003": "11af63112f08699a0ad3013be7ebe8922912f504e935dc67eccbb931309121a9",
    "0004": "cdabd54ec65f31295b74e8e643b0179db4a086d29c53c65d7eb403eefa7bdcfb",
    "0005": "72d37b391b36a2f74a9359e0d109ca36dda4151e7724d2ef45a0202c71eecabb",
    "0006": "a8d997ba2025b605b9a76bc79b127cdc81a10011e714d6a0262e677600db56a6",
}


def revision_modules(directory: Path) -> dict[str, ast.Module]:
    return {
        path.name: ast.parse(path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("*.py"))
    }


def module_constant(module: ast.Module, name: str) -> object:
    """The literal assigned to `name` at module level, read without importing the file."""
    value: object = None
    for node in module.body:
        if isinstance(node, ast.Assign) and [
            t.id for t in node.targets if isinstance(t, ast.Name)
        ] == [name]:
            value = ast.literal_eval(node.value)
    return value


def revision_id_problems(directory: Path) -> list[str]:
    """File prefix equals the id inside, ids are `\\d{4}`, and ids run 0001..N without a gap."""
    modules = revision_modules(directory)
    problems = []
    for name, module in modules.items():
        revision = module_constant(module, "revision")
        if (
            revision != name[:4]
            or not isinstance(revision, str)
            or not REVISION_ID.fullmatch(revision)
        ):
            problems.append(f"{name}: file prefix {name[:4]} but revision id {revision!r}")
    prefixes = sorted(int(name[:4]) for name in modules if name[:4].isdecimal())
    if prefixes != list(range(1, len(modules) + 1)):
        problems.append(f"ids are not contiguous from 0001: {prefixes}")
    return problems


def revision_chain_problems(directory: Path) -> list[str]:
    """A linear chain: each down_revision is the previous id (None for the first). A branch or a
    gap fails here, which also means exactly one head."""
    problems = []
    previous: object = None
    for name, module in revision_modules(directory).items():
        down = module_constant(module, "down_revision")
        if down != previous:
            problems.append(f"{name}: down_revision is {down!r}, expected {previous!r}")
        previous = module_constant(module, "revision")
    return problems


def revision_import_problems(directory: Path) -> list[str]:
    """Revisions import only alembic, sqlalchemy, collections.abc and typing: never the app."""
    problems = []
    for name, module in revision_modules(directory).items():
        for node in ast.walk(module):
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                imported = ["." * node.level + (node.module or "")]
            else:
                continue
            for module_name in imported:
                allowed = (
                    module_name in ALLOWED_IMPORT_MODULES
                    or module_name.split(".")[0] in ALLOWED_IMPORT_ROOTS
                )
                if not allowed:
                    problems.append(f"{name}: imports {module_name!r}")
    return problems


def revision_downgrade_problems(directory: Path) -> list[str]:
    """Forward-only: every revision defines downgrade() as a single `raise`."""
    problems = []
    for name, module in revision_modules(directory).items():
        functions = [
            n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "downgrade"
        ]
        if len(functions) != 1:
            problems.append(f"{name}: expected one downgrade(), found {len(functions)}")
        elif len(functions[0].body) != 1 or not isinstance(functions[0].body[0], ast.Raise):
            problems.append(f"{name}: downgrade() is not a single raise")
    return problems


def frozen_hash_problems(directory: Path, frozen: dict[str, str]) -> list[str]:
    problems = []
    by_prefix = {path.name[:4]: path for path in directory.glob("*.py")}
    for revision, expected in sorted(frozen.items()):
        path = by_prefix.get(revision)
        if path is None:
            problems.append(f"{revision}: a released revision is missing")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            problems.append(f"{path.name}: edited after release (hash differs from FROZEN)")
    return problems


# --- the packaged revisions ---


def test_packaged_revision_ids_match_their_file_prefix_and_are_contiguous() -> None:
    assert revision_id_problems(VERSIONS_DIR) == []


def test_packaged_revisions_form_one_linear_chain() -> None:
    assert revision_chain_problems(VERSIONS_DIR) == []


def test_alembic_sees_one_head_equal_to_the_version_the_app_expects() -> None:
    config = alembic_config(None)  # type: ignore[arg-type]  # reading history needs no connection
    script = ScriptDirectory.from_config(config)
    heads = script.get_heads()
    assert len(heads) == 1
    assert int(heads[0]) == latest_version()


def test_packaged_revisions_import_only_alembic_and_sqlalchemy() -> None:
    assert revision_import_problems(VERSIONS_DIR) == []


def test_packaged_revisions_are_forward_only() -> None:
    assert revision_downgrade_problems(VERSIONS_DIR) == []


def test_released_revisions_are_byte_for_byte_frozen() -> None:
    assert frozen_hash_problems(VERSIONS_DIR, FROZEN) == []


def test_alembic_ini_is_authoring_only_and_points_at_the_packaged_revisions() -> None:
    ini = Path(__file__).resolve().parents[2] / "alembic.ini"
    parser = configparser.ConfigParser()
    parser.read(ini, encoding="utf-8")
    assert parser.sections() == ["alembic"]  # no logging section, no database section
    assert set(parser["alembic"]) == {"script_location", "path_separator"}  # no URL

    script = ScriptDirectory.from_config(Config(str(ini)))

    assert Path(script.dir) == Path(migrations.__file__).parent
    assert script.get_heads() == [f"{latest_version():04d}"]


# --- mutations: each rule fails on a directory that violates it ---


def write(directory: Path, name: str, body: str) -> None:
    (directory / name).write_text(body, encoding="utf-8")


GOOD_DOWNGRADE = 'def downgrade() -> None:\n    raise NotImplementedError("forward-only")\n'


def revision_source(
    revision: str, down: str | None, extra: str = "", downgrade: str = GOOD_DOWNGRADE
) -> str:
    return (
        f"{extra}revision = {revision!r}\ndown_revision = {down!r}\n"
        f"def upgrade() -> None:\n    pass\n{downgrade}"
    )


def test_a_good_directory_passes_every_rule(tmp_path: Path) -> None:
    write(tmp_path, "0001_a.py", revision_source("0001", None, "import sqlalchemy as sa\n"))
    write(tmp_path, "0002_b.py", revision_source("0002", "0001", "from typing import Any\n"))

    assert revision_id_problems(tmp_path) == []
    assert revision_chain_problems(tmp_path) == []
    assert revision_import_problems(tmp_path) == []
    assert revision_downgrade_problems(tmp_path) == []


def test_the_id_gate_catches_a_mismatch_a_missing_id_and_a_gap(tmp_path: Path) -> None:
    write(tmp_path, "0001_a.py", 'revision = "0001"\n')
    write(tmp_path, "0002_b.py", 'revision = "0003"\n')
    write(tmp_path, "0004_c.py", 'revision = "0004"\n')
    write(tmp_path, "0005_d.py", "x = 1\n")

    problems = revision_id_problems(tmp_path)

    assert any("0002_b.py" in p and "'0003'" in p for p in problems)
    assert any("0005_d.py" in p and "None" in p for p in problems)
    assert any("not contiguous" in p for p in problems)


def test_the_id_gate_catches_an_id_that_is_not_four_digits(tmp_path: Path) -> None:
    write(tmp_path, "0001_a.py", 'revision = "1"\n')

    assert any("'1'" in p for p in revision_id_problems(tmp_path))


def test_the_chain_gate_catches_a_branch_and_a_wrong_parent(tmp_path: Path) -> None:
    write(tmp_path, "0001_a.py", revision_source("0001", None))
    write(tmp_path, "0002_b.py", revision_source("0002", "0001"))
    write(tmp_path, "0003_c.py", revision_source("0003", "0001"))  # branches off 0001
    write(tmp_path, "0004_d.py", revision_source("0004", None))  # claims to be a root

    problems = revision_chain_problems(tmp_path)

    assert any("0003_c.py" in p for p in problems)
    assert any("0004_d.py" in p for p in problems)
    assert not any("0002_b.py" in p for p in problems)


@pytest.mark.parametrize(
    "forbidden",
    [
        "import rag_harness_service\n",
        "from rag_harness_service.core import text\n",
        "import psycopg\n",
        "from . import sibling\n",
        "import os\n",
        "from collections import OrderedDict\n",
    ],
)
def test_the_import_gate_catches_a_forbidden_import(tmp_path: Path, forbidden: str) -> None:
    write(tmp_path, "0001_a.py", revision_source("0001", None, forbidden))

    assert len(revision_import_problems(tmp_path)) == 1


@pytest.mark.parametrize(
    "downgrade",
    [
        "def downgrade() -> None:\n    pass\n",
        "def downgrade() -> None:\n    op.execute('DROP TABLE x')\n",
        "def downgrade() -> None:\n    log()\n    raise NotImplementedError\n",
        "",  # no downgrade at all is not forward-only either: the template requires the raise
    ],
)
def test_the_downgrade_gate_catches_a_downgrade_that_does_anything(
    tmp_path: Path, downgrade: str
) -> None:
    write(tmp_path, "0001_a.py", revision_source("0001", None, downgrade=downgrade))

    assert len(revision_downgrade_problems(tmp_path)) == 1


def test_the_frozen_gate_catches_an_edited_and_a_missing_revision(tmp_path: Path) -> None:
    source = revision_source("0001", None)
    write(tmp_path, "0001_a.py", source)
    frozen = {
        "0001": hashlib.sha256(source.encode()).hexdigest(),
        "0002": hashlib.sha256(b"never written").hexdigest(),
    }

    assert frozen_hash_problems(tmp_path, frozen) == ["0002: a released revision is missing"]

    write(tmp_path, "0001_a.py", source + "# one more comment\n")

    assert any(
        "0001_a.py: edited after release" in p for p in frozen_hash_problems(tmp_path, frozen)
    )
