"""Gate for stale authority: nothing reaches stored thread state or stored answers without checking
the CURRENT caller's authority over the sources.

Per unit (a method, or a module function) of the source, three rules:
(a) the compiled graph is touched only through an ALLOWLIST of graph attributes per unit:
    `ainvoke` only in `_run`, `astream` only in `_astream`, `aupdate_state` only in `_fork`, the
    state readers only in the listed methods. Any other attribute (`invoke`, `stream`,
    `astream_events`, `abatch`, `update_state`, `.values` of a state read, ...) is a violation,
    and a grant (`ContinuationGrant(`) is built only in provenance.py;
(b) a unit that reads stored state (a trace, eval example, episode or feedback repository, or a
    graph state read) must call the authority in the same unit, or be listed with a reason;
(c) a trace's `max_classification` is informational: nothing outside the repositories reads it.

Each scanner is a function over a root directory, proven below on small temporary trees (including
every escape a reviewer listed and a stale allowlist row), then run on the real source. The check
is per unit, not an ordering proof: it forces a reader to call the authority, review keeps the rest.
"""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "rag_harness_service"

GRAPH_NAMES = frozenset({"graph", "_graph"})
GRANT_FILE = "services/provenance.py"
STATE_READS = frozenset({"aget_state", "aget_state_history"})

# (file, unit) -> the ONLY graph attributes that unit may touch.
GRAPH_ALLOWED = {
    ("services/rag.py", "RagService._run"): frozenset({"ainvoke"}),
    ("services/rag.py", "RagService._astream"): frozenset({"astream"}),
    ("services/rag.py", "RagService._fork"): frozenset({"aupdate_state"}),
    ("services/rag.py", "RagService._open_thread"): frozenset({"aget_state"}),
    ("services/rag.py", "RagService._stream_events"): frozenset({"aget_state"}),
    ("services/rag.py", "RagService.resume"): frozenset({"aget_state"}),
    ("services/rag.py", "RagService.rewind"): frozenset({"aget_state"}),
    ("services/rag.py", "RagService.list_checkpoints"): frozenset(
        {"aget_state", "aget_state_history"}
    ),
    # The builder of the graph (a StateGraph, not the compiled graph).
    ("harness/graph.py", "build_graph"): frozenset(
        {"add_node", "add_edge", "add_conditional_edges", "compile"}
    ),
    ("evals/e2e.py", "answer_attempts"): frozenset({"aget_state"}),
}

# (method, receiver names): a call `<receiver>.<method>(...)` is a read of stored answers.
STORED_READS = {
    "get": frozenset({"traces", "_traces"}),
    "list_for_thread": frozenset({"traces", "_traces"}),
    "thread_source_doc_ids": frozenset({"traces", "_traces"}),
    "list_for_tenant": frozenset(
        {"eval_dataset", "_eval_dataset", "dataset", "_dataset", "feedback", "_feedback"}
    ),
    "recent": frozenset({"episodic", "_episodic"}),
}
AUTHORITY_CALLS = frozenset(
    {
        "unreadable",
        "authorize_continuation",
        "_authorize_continuation",
        "_open_thread",
        "_readable_trace",
    }
)
# (file, unit) -> why a unit may read stored state without calling the authority.
EXEMPT_READERS = {
    ("services/rag.py", "RagService.list_checkpoints"): "serves each checkpoint's question and "
    "status only, never stored text or documents",
    ("services/feedback.py", "FeedbackService.submit"): "reads only the submitter's own trace "
    "to check it exists and is theirs; serves no stored text",
    ("evals/e2e.py", "answer_attempts"): "reads a fresh thread that the same identity has just "
    "answered through the service, so its sources are the ones that turn retrieved",
}


def _tail_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _units(tree: ast.Module):
    """(unit name, nodes) for each outermost function (`Class.method` or `function`), and the
    module-level remainder as `<module>`."""
    claimed: set[int] = set()
    for top in tree.body:
        scopes = [(None, top)]
        if isinstance(top, ast.ClassDef):
            scopes = [(top.name, member) for member in top.body]
        for owner, scope in scopes:
            if isinstance(scope, ast.FunctionDef | ast.AsyncFunctionDef):
                nodes = list(ast.walk(scope))
                claimed |= {id(node) for node in nodes}
                yield (f"{owner}.{scope.name}" if owner else scope.name), nodes
    rest = [node for node in ast.walk(tree) if id(node) not in claimed]
    yield "<module>", rest


def _is_stored_read(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in STORED_READS
        and _tail_name(node.func.value) in STORED_READS[node.func.attr]
    )


def _graph_attributes(nodes: list[ast.AST]) -> dict[str, int]:
    """graph attribute name -> first line, for every `<graph>.<attr>` access in the unit."""
    found: dict[str, int] = {}
    for node in nodes:
        if isinstance(node, ast.Attribute) and _tail_name(node.value) in GRAPH_NAMES:
            found.setdefault(node.attr, node.lineno)
    return found


def stored_state_problems(root: Path) -> list[str]:
    problems: list[str] = []
    seen_graph: dict[tuple[str, str], set[str]] = {}
    seen_readers: set[tuple[str, str]] = set()
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        if relative.startswith(("repositories/", "migrations/")):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for unit, nodes in _units(tree):
            key = (relative, unit)
            graph = _graph_attributes(nodes)
            allowed = GRAPH_ALLOWED.get(key, frozenset())
            seen_graph[key] = set(graph)
            for attr, line in graph.items():
                if attr not in allowed:
                    problems.append(f"{relative}:{line}: {unit} touches graph.{attr}")
            for node in nodes:
                if (
                    isinstance(node, ast.Call)
                    and _tail_name(node.func) == "ContinuationGrant"
                    and relative != GRANT_FILE
                ):
                    problems.append(f"{relative}:{node.lineno}: ContinuationGrant built outside")
            reads = [node for node in nodes if _is_stored_read(node)]
            touches = bool(reads) or bool(set(graph) & STATE_READS)
            if not touches:
                continue
            seen_readers.add(key)
            authority = any(
                isinstance(node, ast.Call) and _tail_name(node.func) in AUTHORITY_CALLS
                for node in nodes
            )
            if not authority and key not in EXEMPT_READERS:
                problems.append(f"{relative}: {unit} reads stored state without the authority")
    for key, allowed in sorted(GRAPH_ALLOWED.items()):
        if seen_graph.get(key) != set(allowed):
            problems.append(f"{key[0]}:{key[1]}: stale graph allowlist row")
    for key in sorted(set(EXEMPT_READERS) - seen_readers):
        problems.append(f"{key[0]}:{key[1]}: stale exempt row")
    return problems


# ------------------------------------------------------------------ (c) max_classification


def max_classification_reads(root: Path) -> list[str]:
    offenders: list[str] = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        if relative.startswith(("repositories/", "migrations/")):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            reads_attribute = isinstance(node, ast.Attribute) and node.attr == "max_classification"
            reads_by_name = isinstance(node, ast.Constant) and node.value == "max_classification"
            if reads_attribute or reads_by_name:
                offenders.append(f"{relative}:{node.lineno}")
    return offenders


# ------------------------------------------------------------------ proofs on temporary trees


def write(root: Path, relative: str, source: str) -> None:
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")


def method(name: str, body: str, cls: str = "RagService") -> str:
    return f"class {cls}:\n    async def {name}(self):\n        {body}\n"


CLEAN_RAG = """
class RagService:
    async def _run(self):
        return await self._graph.ainvoke({})
    async def _astream(self):
        async for x in self._graph.astream({}):
            yield x
    async def _fork(self):
        return await self._graph.aupdate_state({}, {})
    async def _open_thread(self):
        s = await self._graph.aget_state({})
        return await self._authorize_continuation(s)
    async def _stream_events(self):
        await self._open_thread()
        return await self._graph.aget_state({})
    async def resume(self):
        s = await self._graph.aget_state({})
        return await self._authorize_continuation(s)
    async def rewind(self):
        s = await self._graph.aget_state({})
        return await self._authorize_continuation(s)
    async def list_checkpoints(self):
        await self._graph.aget_state({})
        async for h in self._graph.aget_state_history({}):
            yield h
    async def _authorize_continuation(self, s):
        ids = await self._traces.thread_source_doc_ids("t", "u", "x")
        return await self._authority.authorize_continuation(1, 2, ids)
"""
CLEAN_FEEDBACK = """
class FeedbackService:
    async def submit(self):
        return await self._traces.get("t", "i")
class CandidateReviewService:
    async def list_pending(self):
        await self._feedback.list_for_tenant("t")
        return await self._readable_trace(1, 2)
    async def _readable_trace(self, a, b):
        await self._traces.thread_source_doc_ids("t", "u", "x")
        return await self._authority.unreadable(a, [])
"""
CLEAN_BUILD = """
def build_graph():
    graph.add_node(1)
    graph.add_edge(1, 2)
    graph.add_conditional_edges(1)
    return graph.compile()
"""
CLEAN_E2E = "async def answer_attempts(path):\n    return await path.graph.aget_state({})\n"


def clean_tree(root: Path) -> None:
    write(root, "services/rag.py", CLEAN_RAG)
    write(root, "services/feedback.py", CLEAN_FEEDBACK)
    write(root, "harness/graph.py", CLEAN_BUILD)
    write(root, "evals/e2e.py", CLEAN_E2E)
    write(root, GRANT_FILE, "def mint():\n    return ContinuationGrant('a')\n")
    write(root, "repositories/memory.py", "x = trace.max_classification\n")


def rag_with(root: Path, extra: str) -> None:
    write(root, "services/rag.py", CLEAN_RAG + extra)


def test_a_clean_tree_has_no_problems(tmp_path: Path) -> None:
    clean_tree(tmp_path)

    assert stored_state_problems(tmp_path) == []
    assert max_classification_reads(tmp_path) == []


def test_each_unlisted_graph_method_is_flagged(tmp_path: Path) -> None:
    for name in ("astream_events", "invoke", "stream", "update_state", "abatch", "ainvoke"):
        clean_tree(tmp_path)
        rag_with(
            tmp_path,
            f"    async def sneaky(self):\n        return await self._graph.{name}({{}})\n",
        )

        problems = stored_state_problems(tmp_path)

        assert any(f"RagService.sneaky touches graph.{name}" in p for p in problems), name


def test_a_runner_method_may_not_use_another_graph_method(tmp_path: Path) -> None:
    clean_tree(tmp_path)
    write(
        tmp_path,
        "services/rag.py",
        CLEAN_RAG.replace("self._graph.ainvoke({})", "self._graph.invoke({})"),
    )

    problems = stored_state_problems(tmp_path)

    assert any("RagService._run touches graph.invoke" in p for p in problems)
    assert any("stale graph allowlist row" in p and "_run" in p for p in problems)


def test_a_state_read_in_a_new_method_is_flagged_twice(tmp_path: Path) -> None:
    clean_tree(tmp_path)
    rag_with(
        tmp_path,
        "    async def peek(self):\n        return (await self._graph.aget_state({})).values\n"
        "    async def history(self):\n        return self._graph.aget_state_history({})\n",
    )

    problems = stored_state_problems(tmp_path)

    for unit in ("peek", "history"):
        assert any(f"RagService.{unit} touches graph." in p for p in problems)
        assert (
            f"services/rag.py: RagService.{unit} reads stored state without the authority"
            in problems
        )


def test_a_graph_call_in_another_file_is_flagged(tmp_path: Path) -> None:
    clean_tree(tmp_path)
    write(tmp_path, "api/x.py", "async def f(graph):\n    await graph.astream({})\n")

    assert any(
        p.startswith("api/x.py") and "touches graph.astream" in p
        for p in stored_state_problems(tmp_path)
    )


def test_a_model_ainvoke_is_not_a_graph_call(tmp_path: Path) -> None:
    clean_tree(tmp_path)
    write(tmp_path, "services/eval.py", "async def f(model):\n    await model.ainvoke('x')\n")

    assert stored_state_problems(tmp_path) == []


def test_a_grant_built_outside_provenance_is_flagged(tmp_path: Path) -> None:
    clean_tree(tmp_path)
    write(tmp_path, "services/other.py", "g = ContinuationGrant('a')\n")
    write(tmp_path, "services/more.py", "def f():\n    return provenance.ContinuationGrant('a')\n")

    problems = stored_state_problems(tmp_path)

    assert sorted(p.split(":")[0] for p in problems) == ["services/more.py", "services/other.py"]


def test_a_missing_graph_unit_is_a_stale_row(tmp_path: Path) -> None:
    clean_tree(tmp_path)
    write(
        tmp_path, "services/rag.py", "class RagService:\n    async def _run(self):\n        pass\n"
    )

    assert any("stale graph allowlist row" in p for p in stored_state_problems(tmp_path))


def test_a_trace_read_from_a_new_service_class_is_flagged(tmp_path: Path) -> None:
    clean_tree(tmp_path)
    write(
        tmp_path,
        "services/reports.py",
        method("f", "return await self._traces.get('t', 'i')", "ReportService"),
    )

    assert stored_state_problems(tmp_path) == [
        "services/reports.py: ReportService.f reads stored state without the authority"
    ]


def test_each_stored_repository_read_is_recognised(tmp_path: Path) -> None:
    clean_tree(tmp_path)
    reads = [
        "self._traces.list_for_thread('t', 'x')",
        "self._eval_dataset.list_for_tenant('t')",
        "self._episodic.recent('t', 'u')",
        "self.feedback.list_for_tenant('t')",
    ]
    for index, read in enumerate(reads):
        write(
            tmp_path, f"services/new{index}.py", method("f", f"return await {read}", f"New{index}")
        )

    assert len(stored_state_problems(tmp_path)) == len(reads)


def test_a_reader_method_without_the_authority_is_flagged_even_in_an_authority_class(
    tmp_path: Path,
) -> None:
    clean_tree(tmp_path)
    write(
        tmp_path,
        "services/feedback.py",
        CLEAN_FEEDBACK
        + "    async def sneaky(self):\n        return await self._traces.get('t', 'i')\n",
    )

    (problem,) = stored_state_problems(tmp_path)
    assert problem.endswith(
        "CandidateReviewService.sneaky reads stored state without the authority"
    )


def test_a_read_in_module_code_is_flagged(tmp_path: Path) -> None:
    clean_tree(tmp_path)
    write(tmp_path, "services/free.py", "x = traces.get('t', 'i')\n")

    assert stored_state_problems(tmp_path) == [
        "services/free.py: <module> reads stored state without the authority"
    ]


def test_an_exempt_unit_that_no_longer_reads_is_a_stale_row(tmp_path: Path) -> None:
    clean_tree(tmp_path)
    write(
        tmp_path,
        "services/feedback.py",
        CLEAN_FEEDBACK.replace('return await self._traces.get("t", "i")', "return 1"),
    )

    assert "services/feedback.py:FeedbackService.submit: stale exempt row" in stored_state_problems(
        tmp_path
    )


def test_max_classification_read_outside_the_repositories_is_flagged(tmp_path: Path) -> None:
    clean_tree(tmp_path)
    write(tmp_path, "services/a.py", "ok = trace.max_classification\n")
    write(tmp_path, "services/b.py", "ok = getattr(trace, 'max_classification')\n")
    write(tmp_path, "services/c.py", "TraceRecord(max_classification=None)\n")  # the writer: fine

    assert max_classification_reads(tmp_path) == ["services/a.py:1", "services/b.py:1"]


# ------------------------------------------------------------------ the real source


def test_graph_and_stored_state_are_reached_only_by_allowlisted_units_that_check_authority() -> (
    None
):
    assert stored_state_problems(SRC) == []


def test_max_classification_is_never_read_outside_the_repositories() -> None:
    assert max_classification_reads(SRC) == []
