"""Source gates of the retrieval package: assembly is the only place a RetrievedChunk is built and
the only place chunk text is redacted; the container refuses a profile that cannot serve an
enabled leg."""

import ast
from pathlib import Path

import pytest

from rag_harness_service.container import build_container
from rag_harness_service.core.exceptions import ConfigurationError
from tests.fakes import FakeModelProvider, make_settings

SRC = Path(__file__).resolve().parents[2] / "src" / "rag_harness_service"
RETRIEVAL = SRC / "retrieval"
ASSEMBLY = "stages/assembly.py"
GUARDED_CALLS = {"RetrievedChunk", "redact_pii"}


def _callee(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def guarded_uses(root: Path) -> list[str]:
    """`relative path: name` for every call of, or import of, a guarded name under `root`."""
    found: list[str] = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and _callee(node) in GUARDED_CALLS:
                found.append(f"{relative}: {_callee(node)}")
            elif isinstance(node, ast.ImportFrom) and any(
                alias.name == "redact_pii" for alias in node.names
            ):
                found.append(f"{relative}: redact_pii")
    return found


def test_assembly_is_the_only_constructor_of_retrieved_chunks_and_the_only_redactor():
    uses = guarded_uses(RETRIEVAL)

    assert uses, "the scan found nothing: it is broken"
    assert {use.split(":")[0] for use in uses} == {ASSEMBLY}
    assert {use.split(": ")[1] for use in uses} == GUARDED_CALLS


@pytest.mark.parametrize(
    "source",
    [
        "chunk = RetrievedChunk(chunk_id='a')\n",
        "text = redact_pii(chunk.text).text\n",
        "from rag_harness_service.core.safety import redact_pii\n",
        "text = safety.redact_pii(chunk.text)\n",
    ],
)
def test_the_scan_sees_a_second_path_in_any_retrieval_module(tmp_path, source):
    (tmp_path / "stages").mkdir()
    (tmp_path / "stages" / "assembly.py").write_text("x = RetrievedChunk(a=1)\n")
    (tmp_path / "stages" / "legs.py").write_text(source)

    files = {use.split(":")[0] for use in guarded_uses(tmp_path)}

    assert files == {"stages/assembly.py", "stages/legs.py"}


# ---- the container fails closed on a profile that cannot serve an enabled leg -----------------


def build(**overrides):
    return build_container(make_settings(**overrides), model_provider=FakeModelProvider())


def test_the_default_container_loads_the_default_profile_and_shares_it_with_the_harness():
    container = build()

    assert container.deps.profile is not None
    assert container.deps.profile.profile.name == "default"
    assert container.settings.retrieval_lexical_enabled is True  # hybrid is the default


def test_the_identifier_leg_needs_a_profile_with_identifier_specs():
    with pytest.raises(ConfigurationError, match="identifier"):
        build(retrieval_identifier_enabled=True)  # the default profile has none

    container = build(retrieval_identifier_enabled=True, domain_profile="tech_docs")
    assert container.deps.profile.profile.identifiers


def test_the_lexical_leg_is_served_by_any_profile():
    assert build(retrieval_lexical_enabled=True).deps.profile is not None


def test_an_unknown_profile_stops_startup():
    with pytest.raises(ConfigurationError):
        build(domain_profile="no_such_profile_anywhere")
