"""A refused migration configuration must never echo the secret file's content.

pydantic prints the raw input of a failing BaseSettings, which holds the password file's content
as a plain string. The class is closed three ways: hide_input_in_errors on every settings class
(static gate below), no exception chaining in env.py, and behavior tests with a secret file
PRESENT and the URL missing (the only shape that puts the secret into the failing input).
"""

import ast
import traceback
from pathlib import Path

import pytest
from alembic.config import Config
from alembic.runtime.environment import EnvironmentContext
from alembic.script import ScriptDirectory

from rag_harness_service import migrations
from rag_harness_service.migrations import cli
from rag_harness_service.migrations.connection import MigrationSettings

SENTINEL = "pw-s3ntinel-9x7"  # short: pydantic elides the middle of long values in error text
SRC_DIR = Path(migrations.__file__).parent.parent


@pytest.fixture
def secret_file_present(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "migration_database_password").write_text(SENTINEL, encoding="utf-8")
    monkeypatch.delenv("MIGRATION_DATABASE_URL", raising=False)
    # the class reads its secrets dir at import time, so point the loaded class at the temp dir
    monkeypatch.setitem(MigrationSettings.model_config, "secrets_dir", str(tmp_path))


def _everything_printable(exc: BaseException) -> str:
    return "".join(traceback.format_exception(exc)) + str(exc) + repr(exc)


def test_env_refusal_with_a_secret_file_present_leaks_nothing(secret_file_present: None) -> None:
    config = Config()
    config.set_main_option("script_location", str(Path(migrations.__file__).parent))
    script = ScriptDirectory.from_config(config)

    with pytest.raises(RuntimeError, match="no connection supplied") as raised:
        with EnvironmentContext(config, script, fn=lambda rev, context: []):
            script.run_env()

    assert SENTINEL not in _everything_printable(raised.value)
    assert raised.value.__cause__ is None
    assert raised.value.__suppress_context__


def test_cli_refusal_with_a_secret_file_present_leaks_nothing(
    secret_file_present: None, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main([]) == cli.EXIT_ERROR

    captured = capsys.readouterr()
    assert "database_url" in captured.err
    assert SENTINEL not in captured.out + captured.err


def test_the_validation_error_itself_hides_its_input(secret_file_present: None) -> None:
    with pytest.raises(Exception) as raised:
        MigrationSettings()  # type: ignore[call-arg]
    assert SENTINEL not in _everything_printable(raised.value)


# --- the static gate: no BaseSettings subclass may omit the flag ---


def _import_names(tree: ast.Module, root_name: str) -> tuple[set[str], set[str], dict[str, str]]:
    """(local names bound to BaseSettings, local names bound to the pydantic_settings module,
    {local name: 'dotted.module::Class'} for names imported from the project's own modules)."""
    settings_names: set[str] = set()
    module_names: set[str] = set()
    project: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                local = alias.asname or alias.name
                if node.module.startswith("pydantic_settings") and alias.name == "BaseSettings":
                    settings_names.add(local)
                elif node.module.split(".")[0] == root_name:
                    project[local] = f"{node.module}::{alias.name}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "pydantic_settings":
                    module_names.add(alias.asname or alias.name)
    return settings_names, module_names, project


def _config_sets_flag(node: ast.ClassDef) -> bool:
    for statement in node.body:
        if isinstance(statement, ast.Assign):
            targets, value = statement.targets, statement.value
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            targets, value = [statement.target], statement.value
        else:
            continue
        if not any(isinstance(t, ast.Name) and t.id == "model_config" for t in targets):
            continue
        if isinstance(value, ast.Call):  # SettingsConfigDict(hide_input_in_errors=True, ...)
            pairs = [(k.arg, k.value) for k in value.keywords]
        elif isinstance(value, ast.Dict):  # {"hide_input_in_errors": True, ...}
            pairs = [
                (k.value, v)
                for k, v in zip(value.keys, value.values, strict=True)
                if isinstance(k, ast.Constant)
            ]
        else:
            continue
        if any(
            name == "hide_input_in_errors" and isinstance(v, ast.Constant) and v.value is True
            for name, v in pairs
        ):
            return True
    return False


def settings_classes_without_the_flag(root: Path) -> list[str]:
    """Every class under `root` deriving (transitively) from pydantic_settings.BaseSettings whose
    own or inherited model_config does not set hide_input_in_errors=True.

    Classes are keyed by `module::name` (never by bare name, so a flagged class cannot mask an
    unflagged one elsewhere). Bases resolve through import aliases (`BaseSettings as BS`,
    `import pydantic_settings as ps`), same-module classes and `from <project module> import`."""
    root_name = root.name
    classes: dict[str, tuple[list[str], bool]] = {}  # key -> (resolved base keys, flagged)
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        dotted = ".".join([root_name, *path.relative_to(root).with_suffix("").parts])
        dotted = dotted.removesuffix(".__init__")
        settings_names, module_names, project = _import_names(tree, root_name)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            bases = []
            for base in node.bases:
                if isinstance(base, ast.Name):
                    if base.id in settings_names:
                        bases.append("BaseSettings")
                    else:
                        bases.append(project.get(base.id, f"{dotted}::{base.id}"))
                elif (
                    isinstance(base, ast.Attribute)
                    and isinstance(base.value, ast.Name)
                    and base.value.id in module_names
                    and base.attr == "BaseSettings"
                ):
                    bases.append("BaseSettings")
            classes[f"{dotted}::{node.name}"] = (bases, _config_sets_flag(node))

    def is_settings(key: str, seen: frozenset[str] = frozenset()) -> bool:
        if key == "BaseSettings":
            return True
        if key not in classes or key in seen:
            return False
        return any(is_settings(b, seen | {key}) for b in classes[key][0])

    def has_flag(key: str, seen: frozenset[str] = frozenset()) -> bool:
        if key not in classes or key in seen:
            return False
        bases, own = classes[key]
        return own or any(has_flag(b, seen | {key}) for b in bases)

    return sorted(
        key
        for key, (bases, _) in classes.items()
        if any(is_settings(b) for b in bases) and not has_flag(key)
    )


def test_every_settings_class_hides_its_input_in_errors() -> None:
    assert settings_classes_without_the_flag(SRC_DIR) == []


def test_the_scan_finds_the_real_settings_classes() -> None:
    names = {
        node.name
        for path in SRC_DIR.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.ClassDef)
        and any(getattr(b, "id", "") == "BaseSettings" for b in node.bases)
    }
    assert {"Settings", "MigrationSettings"} <= names


IMPORT = "from pydantic_settings import BaseSettings, SettingsConfigDict\n"


def write_package(tmp_path: Path, files: dict[str, str]) -> Path:
    package = tmp_path / "pkg"
    package.mkdir()
    for name, source in files.items():
        (package / name).write_text(source, encoding="utf-8")
    return package


def test_the_static_gate_catches_a_missing_flag_an_inherited_one_and_a_subclass(
    tmp_path: Path,
) -> None:
    package = write_package(
        tmp_path,
        {
            "a.py": IMPORT + "class Bad(BaseSettings):\n"
            "    model_config = SettingsConfigDict(extra='ignore')\n"
            "class Good(BaseSettings):\n"
            "    model_config = SettingsConfigDict(hide_input_in_errors=True)\n"
            "class Child(Good):\n    pass\n"
            "class BadChild(Bad):\n    pass\n"
            "class Off(BaseSettings):\n"
            "    model_config = SettingsConfigDict(hide_input_in_errors=False)\n"
            "class NoConfig(BaseSettings):\n    pass\n"
            "class Unrelated:\n    pass\n"
        },
    )

    assert settings_classes_without_the_flag(package) == [
        "pkg.a::Bad",
        "pkg.a::BadChild",
        "pkg.a::NoConfig",
        "pkg.a::Off",
    ]


def test_a_flagged_class_of_the_same_name_in_another_module_does_not_mask_an_unflagged_one(
    tmp_path: Path,
) -> None:
    package = write_package(
        tmp_path,
        {
            "a.py": IMPORT + "class Plain(BaseSettings):\n    pass\n",
            "b.py": IMPORT + "class Plain(BaseSettings):\n"
            "    model_config = SettingsConfigDict(hide_input_in_errors=True)\n",
            "c.py": "from pkg.b import Plain\nclass Sub(Plain):\n    pass\n",
        },
    )

    assert settings_classes_without_the_flag(package) == ["pkg.a::Plain"]


def test_aliased_imports_of_base_settings_are_still_detected(tmp_path: Path) -> None:
    package = write_package(
        tmp_path,
        {
            "a.py": "from pydantic_settings import BaseSettings as BS\nclass X(BS):\n    pass\n",
            "b.py": "import pydantic_settings as ps\nclass Y(ps.BaseSettings):\n    pass\n",
            "c.py": "import pydantic_settings as p\nclass Z(p.BaseSettings):\n    x = 1\n",
        },
    )

    assert settings_classes_without_the_flag(package) == ["pkg.a::X", "pkg.b::Y", "pkg.c::Z"]


def test_dict_form_and_annotated_model_config_count_as_flagged(tmp_path: Path) -> None:
    package = write_package(
        tmp_path,
        {
            "a.py": IMPORT + "from typing import ClassVar\n"
            "class AsDict(BaseSettings):\n"
            "    model_config = {'hide_input_in_errors': True}\n"
            "class Annotated(BaseSettings):\n"
            "    model_config: ClassVar[SettingsConfigDict] = "
            "SettingsConfigDict(hide_input_in_errors=True)\n"
            "class DictOff(BaseSettings):\n"
            "    model_config = {'hide_input_in_errors': False}\n"
        },
    )

    assert settings_classes_without_the_flag(package) == ["pkg.a::DictOff"]
