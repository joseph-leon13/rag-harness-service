"""One constructor for every 404, and one place that writes a 404 status.

A resource that is missing and one the caller may not read must produce the same error. That holds
by construction when every `NotFoundError` (the base class and every subclass, resolved from the
class hierarchy at test time, so a new subclass is covered the moment it exists) is built in exactly
one place, `unavailable(kind, key)` in core/exceptions.py, and when no code outside the error
envelope (api/errors.py) writes a 404 status itself (`HTTPException(404)`, `status_code=404`,
`JSONResponse(404)`, `HTTP_404_NOT_FOUND`).

Both gates are functions over a root directory so they can be proven on tmp trees. They follow
`from x import Name as Alias` imports and `Alias = Name` assignments inside a file.
"""

import ast
import gc
from pathlib import Path

import pytest

from rag_harness_service.core import exceptions
from tests.modelpathgate import SRC_ROOT


def not_found_class_names() -> frozenset[str]:
    """NotFoundError and every subclass of it, from the live class hierarchy."""
    found: set[type] = set()
    pending = [exceptions.NotFoundError]
    while pending:
        cls = pending.pop()
        if cls not in found:
            found.add(cls)
            pending.extend(cls.__subclasses__())
    return frozenset(cls.__name__ for cls in found)


EXCEPTIONS_FILE = "core/exceptions.py"
ENVELOPE_FILE = "api/errors.py"  # the one place that turns an error into a status and a body


def _name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    return node.attr if isinstance(node, ast.Attribute) else ""


def _names_in_file(tree: ast.AST, guarded: frozenset[str]) -> frozenset[str]:
    """The guarded names plus any alias this file gives them (an `as` import or an assignment)."""
    names = set(guarded)
    changed = True
    while changed:  # an alias of an alias
        changed = False
        for node in ast.walk(tree):
            pairs: list[tuple[str, str]] = []
            if isinstance(node, ast.ImportFrom | ast.Import):
                pairs = [(a.name.rsplit(".", 1)[-1], a.asname) for a in node.names if a.asname]
            elif isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name):
                    pairs = [(_name(node.value), target.id)]
            for original, alias in pairs:
                if original in names and alias not in names:
                    names.add(alias)
                    changed = True
    return frozenset(names)


def constructions_outside_unavailable(
    root: Path, guarded: frozenset[str] | None = None
) -> list[str]:
    """`path:line Class` for every construction (a call, a bare `raise Class`, or a subclass
    definition) of a NotFoundError class that is not the one inside `unavailable`, which builds it
    through a table and never by name. A subclass may be DEFINED only in core/exceptions.py."""
    guarded = not_found_class_names() if guarded is None else guarded
    offenders = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = _names_in_file(tree, guarded)
        for node in ast.walk(tree):
            built = ""
            if isinstance(node, ast.Call) and _name(node.func) in names:
                built = _name(node.func)
            elif isinstance(node, ast.Raise) and node.exc is not None and _name(node.exc) in names:
                built = _name(node.exc)  # `raise Class` constructs it too
            elif isinstance(node, ast.ClassDef) and relative != EXCEPTIONS_FILE:
                built = next((_name(base) for base in node.bases if _name(base) in names), "")
            if built:
                offenders.append(f"{relative}:{node.lineno} {built}")
    return offenders


STATUS_CALLS = frozenset(
    {"HTTPException", "StarletteHTTPException", "JSONResponse", "Response", "error_response"}
)


def _is_404(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and node.value == 404


def status_404_writes(root: Path) -> list[str]:
    """`path:line` for every place outside the envelope that writes a 404 status by hand."""
    offenders = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        if relative == ENVELOPE_FILE:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            hit = False
            if isinstance(node, ast.Call):
                hit = any(
                    k.arg in {"status_code", "http_status"} and _is_404(k.value)
                    for k in node.keywords
                ) or (
                    _name(node.func) in STATUS_CALLS
                    and _is_404(node.args[0] if node.args else None)
                )
            elif _name(node) == "HTTP_404_NOT_FOUND":
                hit = True
            elif isinstance(node, ast.Assign) and relative != EXCEPTIONS_FILE:
                # `http_status = 404` or `code, http_status = "X", 404` on an error class
                targets = [t for t in node.targets for t in getattr(t, "elts", [t])]
                values = getattr(node.value, "elts", [node.value])
                hit = any(_name(t) == "http_status" for t in targets) and any(
                    _is_404(v) for v in values
                )
            if hit:
                offenders.append(f"{relative}:{node.lineno}")
    return offenders


# --- the real tree --------------------------------------------------------------------------


def test_every_not_found_error_is_built_only_inside_unavailable() -> None:
    assert constructions_outside_unavailable(SRC_ROOT) == []


def test_no_404_status_is_written_outside_the_error_envelope() -> None:
    assert status_404_writes(SRC_ROOT) == []


def test_the_hierarchy_resolution_sees_the_real_classes() -> None:
    names = not_found_class_names()

    assert {"NotFoundError", "DocumentNotFoundError", "UnknownFlagError"} <= names
    assert "ConflictError" not in names


def test_unavailable_builds_every_not_found_class_and_only_those() -> None:
    built = {type(exceptions.unavailable(kind, "k")).__name__ for kind in exceptions._UNAVAILABLE}

    # every class is reachable through `unavailable`, so there is never a reason to name one
    assert built == not_found_class_names()
    with pytest.raises(ValueError):
        exceptions.unavailable("nonsense", "k")


def test_unavailable_keeps_the_existing_bodies() -> None:
    flag = exceptions.unavailable("flag", "nope")
    checkpoint = exceptions.unavailable("checkpoint", "c")

    assert (flag.code, flag.message, flag.details) == (
        "UNKNOWN_FLAG",
        "unknown flag: 'nope'",
        {"flag": "nope"},
    )
    assert (checkpoint.code, checkpoint.message, checkpoint.details) == (
        "NOT_FOUND",
        "checkpoint not found",
        {},
    )


def test_a_missing_and_an_unreadable_resource_build_identical_errors() -> None:
    for kind in exceptions._UNAVAILABLE:
        first, second = exceptions.unavailable(kind, "k1"), exceptions.unavailable(kind, "k1")
        assert (type(first), first.code, first.message, first.details, first.http_status) == (
            type(second),
            second.code,
            second.message,
            second.details,
            second.http_status,
        )


# --- proofs on tmp trees --------------------------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        "def f():\n    raise DocumentNotFoundError('nope')\n",
        "def f():\n    raise exceptions.JobNotFoundError('nope', details={})\n",
        "def f():\n    raise TraceNotFoundError\n",
        "def f():\n    return FeedbackNotFoundError('x')\n",
        "def f():\n    raise ThreadNotFoundError('thread not found')\n",
        "def f():\n    raise NotFoundError('bare base class')\n",
        "def f():\n    raise UnknownFlagError('flag')\n",
        "class Mine(DocumentNotFoundError):\n    pass\n",
        "class Mine(NotFoundError):\n    pass\n",
        "from x import DocumentNotFoundError as Gone\n\ndef f():\n    raise Gone('x')\n",
        "Alias = JobNotFoundError\n\ndef f():\n    raise Alias('x')\n",
    ],
)
def test_the_construction_gate_flags_each_escape_in_a_tmp_tree(tmp_path: Path, source: str) -> None:
    (tmp_path / "services").mkdir()
    (tmp_path / "services" / "bad.py").write_text(source, encoding="utf-8")

    assert len(constructions_outside_unavailable(tmp_path)) == 1


def test_the_construction_gate_resolves_a_new_subclass_from_the_hierarchy(tmp_path: Path) -> None:
    class BrandNewNotFoundError(exceptions.NotFoundError):
        pass

    try:
        assert "BrandNewNotFoundError" in not_found_class_names()
        (tmp_path / "bad.py").write_text("raise BrandNewNotFoundError('x')\n", encoding="utf-8")
        assert constructions_outside_unavailable(tmp_path) == ["bad.py:1 BrandNewNotFoundError"]
    finally:
        del BrandNewNotFoundError
        gc.collect()  # a class is in reference cycles: drop it so no other test sees it
    assert "BrandNewNotFoundError" not in not_found_class_names()


def test_the_construction_gate_ignores_catching_and_naming_without_constructing(
    tmp_path: Path,
) -> None:
    source = (
        "def f(e):\n"
        "    try:\n        pass\n"
        "    except DocumentNotFoundError:\n        pass\n"
        "    return isinstance(e, JobNotFoundError)\n"
    )
    (tmp_path / "ok.py").write_text(source, encoding="utf-8")

    assert constructions_outside_unavailable(tmp_path) == []


@pytest.mark.parametrize(
    "source",
    [
        "from fastapi import HTTPException\n\ndef f():\n    raise HTTPException(404, 'x')\n",
        "def f():\n    raise HTTPException(status_code=404, detail='x')\n",
        "def f():\n    return JSONResponse(status_code=404, content={})\n",
        "def f():\n    return JSONResponse(404, {})\n",
        "def f():\n    return error_response(404, 'CODE', 'msg')\n",
        "def f(app):\n    return Response(status_code=404)\n",
        "from starlette import status\n\nx = status.HTTP_404_NOT_FOUND\n",
        "class Mine(ServiceError):\n    code, http_status = 'X', 404\n",
        "class Mine(ServiceError):\n    http_status = 404\n",
    ],
)
def test_the_status_gate_flags_a_hand_written_404_in_a_tmp_tree(
    tmp_path: Path, source: str
) -> None:
    (tmp_path / "api").mkdir()
    (tmp_path / "api" / "bad.py").write_text(source, encoding="utf-8")

    assert len(status_404_writes(tmp_path)) == 1


def test_the_status_gate_allows_the_envelope_and_other_statuses(tmp_path: Path) -> None:
    (tmp_path / "api").mkdir()
    (tmp_path / "api" / "errors.py").write_text(
        "def f():\n    return JSONResponse(status_code=404, content={})\n", encoding="utf-8"
    )
    (tmp_path / "api" / "ok.py").write_text(
        "def f():\n    raise HTTPException(409, 'x')\ndef g(r):\n    return r.status_code == 404\n",
        encoding="utf-8",
    )

    assert status_404_writes(tmp_path) == []
