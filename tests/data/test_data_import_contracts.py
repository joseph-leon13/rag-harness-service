"""Keeps the import-linter configuration honest (the contracts themselves run as `lint-imports`).

Contract C2 lists its source modules explicitly, because import-linter finds nothing when a
forbidden module lies inside its own source package. An explicit list can go stale, so this test
compares it with the package on disk: a new top-level module or package that is not listed would
be exempt from the rule "the app reaches migrations only through migrations.versioning".
"""

import tomllib
from pathlib import Path
from typing import Any

import pytest

from rag_harness_service import migrations

PACKAGE_DIR = Path(migrations.__file__).parent.parent
PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"
ROOT = "rag_harness_service"


def importlinter_config() -> dict[str, Any]:
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["tool"]["importlinter"]


def contract(config: dict[str, Any], contract_id: str) -> dict[str, Any]:
    (found,) = [c for c in config["contracts"] if c["id"] == contract_id]
    return found


def top_level_names(package_dir: Path) -> set[str]:
    names = set()
    for entry in package_dir.iterdir():
        if entry.is_dir() and (entry / "__init__.py").exists():
            names.add(entry.name)
        elif entry.suffix == ".py" and entry.name != "__init__.py":
            names.add(entry.stem)
    return names


def missing_sources(config: dict[str, Any], package_dir: Path) -> set[str]:
    listed = {m.removeprefix(f"{ROOT}.") for m in contract(config, "C2")["source_modules"]}
    return top_level_names(package_dir) - {"migrations"} - listed


def test_the_two_contracts_exist_with_their_intended_shape() -> None:
    config = importlinter_config()
    assert config["root_package"] == ROOT
    assert config["include_external_packages"] is True
    c1, c2 = contract(config, "C1"), contract(config, "C2")
    assert c1["type"] == c2["type"] == "forbidden"
    assert c1["source_modules"] == [ROOT]
    assert set(c1["forbidden_modules"]) == {"sqlalchemy", "alembic"}
    assert f"{ROOT}.migrations.versioning" not in c2["forbidden_modules"]
    assert not any(m.startswith(f"{ROOT}.migrations") for m in c2["source_modules"])


def test_every_top_level_module_but_migrations_is_a_source_of_contract_c2() -> None:
    assert missing_sources(importlinter_config(), PACKAGE_DIR) == set()


def test_c2_forbids_every_migrations_module_except_versioning() -> None:
    forbidden = {
        m.removeprefix(f"{ROOT}.migrations.")
        for m in contract(importlinter_config(), "C2")["forbidden_modules"]
    }
    on_disk = {p.stem for p in (PACKAGE_DIR / "migrations").glob("*.py")} - {
        "__init__",
        "versioning",
    }
    assert forbidden == on_disk


def test_the_source_list_check_reports_a_new_unlisted_package(tmp_path: Path) -> None:
    for name in ("api", "core", "migrations", "newpkg"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "main.py").write_text("", encoding="utf-8")
    (tmp_path / "__init__.py").write_text("", encoding="utf-8")
    config = {
        "contracts": [
            {"id": "C2", "source_modules": [f"{ROOT}.api", f"{ROOT}.core", f"{ROOT}.main"]}
        ]
    }

    assert missing_sources(config, tmp_path) == {"newpkg"}


@pytest.mark.parametrize("listed", [["api"], ["api", "newpkg"]])
def test_a_listed_set_without_the_new_module_is_incomplete(
    tmp_path: Path, listed: list[str]
) -> None:
    for name in ("api", "newpkg"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "__init__.py").write_text("", encoding="utf-8")
    config = {"contracts": [{"id": "C2", "source_modules": [f"{ROOT}.{n}" for n in listed]}]}

    assert missing_sources(config, tmp_path) == ({"newpkg"} if "newpkg" not in listed else set())
