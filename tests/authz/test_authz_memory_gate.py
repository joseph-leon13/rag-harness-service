"""Class A on the in-memory backend and the retrieval pipeline: no read builds its own rule.

Three source gates, each a function over a root directory and proven on a tmp tree, plus the runtime
guard and the behaviour of attribute visibility through the memory repository and the verify stage:

- Store reads: the vector repository touches `self._store` only in an allowlisted method set;
  every read gets its documents from `visible_entries(self._store, tenant, scope)`.
- Signatures: every public method of `VectorRepository` takes a `scope`, or is named in
  `UNSCOPED_BY_DESIGN` with its reason (and a stale row fails).
- Clearance: a clearance comparison written by hand (`.rank` compared, `can_access`,
  `readable_classifications`) lives only in `authz/` or in an allowlisted legacy or eval file.
- The wrapper every repository inherits refuses a non-`VisibilityScope` and another tenant's scope.
"""

import ast
import inspect
from collections.abc import Callable
from pathlib import Path

import pytest

from rag_harness_service.authz.predicate import DocAttributes
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.core.text import GUARDED_MARKER
from rag_harness_service.models.domain import ChunkRecord, LexicalTerm
from rag_harness_service.repositories.base import Bm25Params, VectorRepository
from rag_harness_service.repositories.memory import InMemoryVectorRepository
from rag_harness_service.retrieval.config import BASELINE_DENSE
from rag_harness_service.retrieval.contracts import Candidate, RetrievalRequest
from rag_harness_service.retrieval.stages.filtering import PermissionFilter
from tests.authzhelpers import scope_allowing, scope_for
from tests.modelpathgate import SRC_ROOT

# ----------------------------------------------------------------- memory store reads

# Methods of InMemoryVectorRepository that may touch `self._store` directly: construction, the
# writes, and the reads that are unscoped by design (see UNSCOPED_BY_DESIGN).
STORE_METHODS = frozenset(
    {
        "__init__",
        "upsert_document",
        "get_document",
        "delete_document",
        "reclassify_document",
        "list_document_ids",
        "count",
    }
)
MEMORY_REPOSITORY = "repositories/memory.py"
MEMORY_CLASS = "InMemoryVectorRepository"


def _is_store(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "_store"
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    )


def store_reads_outside_the_allowlist(root: Path) -> list[str]:
    """`self._store` in a method outside STORE_METHODS, unless it is the first argument of a
    `visible_entries(...)` call (the one filtered way in)."""
    tree = ast.parse((root / MEMORY_REPOSITORY).read_text())
    problems: list[str] = []
    for cls in (
        n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == MEMORY_CLASS
    ):
        for method in (
            n for n in cls.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
        ):
            if method.name in STORE_METHODS:
                continue
            sanctioned = {
                id(call.args[0])
                for call in ast.walk(method)
                if isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == "visible_entries"
                and call.args
            }
            for node in ast.walk(method):
                if _is_store(node) and id(node) not in sanctioned:
                    problems.append(f"{MEMORY_CLASS}.{method.name}: line {node.lineno}")
    return problems


def stale_store_methods(root: Path) -> list[str]:
    tree = ast.parse((root / MEMORY_REPOSITORY).read_text())
    present = {
        n.name
        for cls in ast.walk(tree)
        if isinstance(cls, ast.ClassDef) and cls.name == MEMORY_CLASS
        for n in cls.body
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
    }
    return sorted(STORE_METHODS - present)


# ------------------------------------------------------------------ scope in signatures

# Public VectorRepository methods without a `scope`, each with the reason it needs none.
UNSCOPED_BY_DESIGN = {
    "upsert_document": "a write; the document guard decides, not a read filter",
    "get_document": "the replace pre-check and guard flows must see a hidden row; "
    "a request path uses get_visible_document",
    "get_document_classification": "evals compare against the stored classification; unscoped read",
    "delete_document": "a write; the document guard decides",
    "reclassify_document": "a write; the document guard decides",
    "list_document_ids": "eval/maintenance only, an existence oracle by design",
    "count": "a tenant-wide chunk count for operations, never returned to a caller",
}
BASE = "repositories/base.py"


def unscoped_vector_methods(root: Path) -> list[str]:
    tree = ast.parse((root / BASE).read_text())
    cls = next(
        n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "VectorRepository"
    )
    problems = []
    for method in (n for n in cls.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)):
        if method.name.startswith("_") or method.name in UNSCOPED_BY_DESIGN:
            continue
        names = {a.arg for a in (*method.args.args, *method.args.kwonlyargs)}
        if "scope" not in names:
            problems.append(method.name)
    return problems


def stale_unscoped_rows(root: Path) -> list[str]:
    tree = ast.parse((root / BASE).read_text())
    cls = next(
        n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "VectorRepository"
    )
    present = {n.name for n in cls.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)}
    scoped = {
        m.name
        for m in cls.body
        if isinstance(m, ast.FunctionDef | ast.AsyncFunctionDef)
        and "scope" in {a.arg for a in (*m.args.args, *m.args.kwonlyargs)}
    }
    return sorted(name for name in UNSCOPED_BY_DESIGN if name not in present or name in scoped)


# ---------------------------------------------------------------- hand-written clearance

# Files outside `authz/` that still compare clearances by hand, with why. The first group is the
# document write side and the review queue (they move to the engine with the write-side work); the
# second is eval code that builds its own expected visibility as an independent oracle.
HAND_WRITTEN_CLEARANCE_ALLOWLIST = {
    "core/security/identity.py": "Identity.can_access, until its last caller is gone",
    "services/document_policy.py": "write-side guards, moving to the engine",
    "services/feedback.py": "review-queue readability, moving to the engine",
    "services/ingestion.py": "submit-time classification check, moving to the engine",
    "evals/miss_tags.py": "eval oracle: expected visibility, computed independently",
    "evals/runner.py": "eval oracle: expected visibility, computed independently",
    "evals/synthetic/generator.py": "synthetic corpus design, not an access decision",
}
CLEARANCE_CALLS = frozenset({"can_access", "readable_classifications"})


def _compares_rank(node: ast.AST) -> bool:
    return isinstance(node, ast.Compare) and any(
        isinstance(side, ast.Attribute) and side.attr == "rank"
        for side in (node.left, *node.comparators)
    )


def _calls_clearance_check(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in CLEARANCE_CALLS
    )


def files_with_hand_written_clearance(root: Path) -> set[str]:
    found: set[str] = set()
    for path in root.rglob("*.py"):
        relative = path.relative_to(root).as_posix()
        if relative.startswith("authz/"):
            continue
        tree = ast.parse(path.read_text())
        if any(_compares_rank(n) or _calls_clearance_check(n) for n in ast.walk(tree)):
            found.add(relative)
    return found


def hand_written_clearance_problems(root: Path) -> list[str]:
    found = files_with_hand_written_clearance(root)
    allowed = set(HAND_WRITTEN_CLEARANCE_ALLOWLIST)
    return sorted(
        [f"{path}: clearance compared by hand" for path in found - allowed]
        + [f"{path}: stale allowlist row" for path in allowed - found]
    )


# ------------------------------------------------------------------ callers of unscoped reads

# Calls to the unscoped VectorRepository reads allowed outside repositories/, each exact.
UNSCOPED_READ_METHODS = frozenset(
    {"get_document", "get_document_classification", "list_document_ids", "count"}
)
UNSCOPED_READ_CALLERS = {
    ("services/ingestion.py", "get_document"): "the replace pre-check must see a hidden row",
    ("services/documents.py", "get_document"): "document read, until the write-side work scopes it",
    ("evals/runner.py", "list_document_ids"): "eval corpus listing, an oracle by design",
    ("evals/runner.py", "get_document_classification"): "eval expected-visibility oracle",
}


def _receiver_names_a_vector_repository(node: ast.Attribute) -> bool:
    value = node.value
    name = value.id if isinstance(value, ast.Name) else getattr(value, "attr", "")
    return "vector" in name


def unscoped_read_calls(root: Path) -> set[tuple[str, str]]:
    """(file, method) for each call to an unscoped read outside repositories/. `count` is also a
    str/list method, so it only counts on a receiver whose name contains `vector`."""
    found: set[tuple[str, str]] = set()
    for path in root.rglob("*.py"):
        relative = path.relative_to(root).as_posix()
        if relative.startswith("repositories/"):
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in UNSCOPED_READ_METHODS
                and (node.func.attr != "count" or _receiver_names_a_vector_repository(node.func))
            ):
                found.add((relative, node.func.attr))
    return found


def unscoped_read_caller_problems(root: Path) -> list[str]:
    found = unscoped_read_calls(root)
    allowed = set(UNSCOPED_READ_CALLERS)
    return sorted(
        [f"{path}: unscoped {method} call" for path, method in found - allowed]
        + [f"{path}: stale allowlist row for {method}" for path, method in allowed - found]
    )


# ------------------------------------------------------------------------- real tree is clean


def test_real_tree_the_memory_repository_reads_only_through_visible_entries() -> None:
    assert store_reads_outside_the_allowlist(SRC_ROOT) == []
    assert stale_store_methods(SRC_ROOT) == []


def test_real_tree_every_vector_repository_method_takes_a_scope_or_is_unscoped_by_design() -> None:
    assert unscoped_vector_methods(SRC_ROOT) == []
    assert stale_unscoped_rows(SRC_ROOT) == []


def test_real_tree_unscoped_reads_are_called_only_from_the_allowlisted_files() -> None:
    assert unscoped_read_caller_problems(SRC_ROOT) == []


def test_real_tree_clearance_is_compared_by_hand_only_in_the_allowlisted_files() -> None:
    assert hand_written_clearance_problems(SRC_ROOT) == []


# ------------------------------------------------------------------------- gates on tmp trees


def _tree(tmp_path: Path, files: dict[str, str]) -> Path:
    for relative, text in files.items():
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    return tmp_path


MEMORY_OK = """
class InMemoryVectorRepository:
    def __init__(self):
        self._store = {}
    async def count(self, tenant_id):
        return len(self._store)
    async def search(self, tenant_id, *, scope):
        return visible_entries(self._store, tenant_id, scope)
"""
UNSCOPED_NAMES = "\n".join(f"    async def {name}(self): ..." for name in UNSCOPED_BY_DESIGN)
BASE_OK = f"""
class VectorRepository:
{UNSCOPED_NAMES}
    async def search(self, tenant_id, *, scope): ...
"""


def test_store_reads_gate_passes_the_sanctioned_shapes(tmp_path: Path) -> None:
    assert store_reads_outside_the_allowlist(_tree(tmp_path, {MEMORY_REPOSITORY: MEMORY_OK})) == []


def test_store_reads_gate_flags_a_new_method_that_iterates_the_store(tmp_path: Path) -> None:
    leaky = (
        MEMORY_OK
        + "    async def list_everything(self, tenant_id):\n        return list(self._store)\n"
    )
    problems = store_reads_outside_the_allowlist(_tree(tmp_path, {MEMORY_REPOSITORY: leaky}))
    assert problems and "list_everything" in problems[0]


def test_store_reads_gate_flags_a_read_that_bypasses_visible_entries_inside_a_scoped_method(
    tmp_path: Path,
) -> None:
    bypass = MEMORY_OK.replace(
        "visible_entries(self._store, tenant_id, scope)", "self._store[tenant_id]"
    )
    problems = store_reads_outside_the_allowlist(_tree(tmp_path, {MEMORY_REPOSITORY: bypass}))
    assert problems and "search" in problems[0]


def test_store_reads_gate_reports_an_allowlist_row_that_names_no_method(tmp_path: Path) -> None:
    assert "get_document" in stale_store_methods(_tree(tmp_path, {MEMORY_REPOSITORY: MEMORY_OK}))


def test_scope_signature_gate_passes_scoped_and_named_methods(tmp_path: Path) -> None:
    root = _tree(tmp_path, {BASE: BASE_OK})
    assert unscoped_vector_methods(root) == []
    assert stale_unscoped_rows(root) == []


def test_scope_signature_gate_flags_a_new_unscoped_read(tmp_path: Path) -> None:
    root = _tree(tmp_path, {BASE: BASE_OK + "    async def fetch_chunks(self, tenant_id): ...\n"})
    assert unscoped_vector_methods(root) == ["fetch_chunks"]


def test_scope_signature_gate_flags_a_search_that_lost_its_scope(tmp_path: Path) -> None:
    root = _tree(
        tmp_path, {BASE: BASE_OK.replace("(self, tenant_id, *, scope)", "(self, tenant_id)")}
    )
    assert unscoped_vector_methods(root) == ["search"]


def test_scope_signature_gate_reports_a_stale_row_for_a_removed_or_now_scoped_method(
    tmp_path: Path,
) -> None:
    removed = BASE_OK.replace("    async def count(self): ...\n", "")
    assert stale_unscoped_rows(_tree(tmp_path / "a", {BASE: removed})) == ["count"]
    scoped = BASE_OK.replace("async def count(self)", "async def count(self, *, scope)")
    assert stale_unscoped_rows(_tree(tmp_path / "b", {BASE: scoped})) == ["count"]


def test_hand_written_clearance_gate_passes_a_tree_with_only_the_allowlisted_files(
    tmp_path: Path,
) -> None:
    files = {path: "x = a.rank <= b.rank\n" for path in HAND_WRITTEN_CLEARANCE_ALLOWLIST}
    files["authz/predicate.py"] = "x = a.rank <= b.rank\n"
    assert hand_written_clearance_problems(_tree(tmp_path, files)) == []


@pytest.mark.parametrize(
    "line",
    [
        "ok = doc.classification.rank <= caller.clearance.rank",
        "ok = caller.can_access(doc)",
        "s = caller.readable_classifications()",
    ],
)
def test_hand_written_clearance_gate_flags_a_hand_written_clearance_check_in_a_new_file(
    tmp_path: Path, line: str
) -> None:
    files = {path: "x = a.rank <= b.rank\n" for path in HAND_WRITTEN_CLEARANCE_ALLOWLIST}
    files["repositories/greedy.py"] = line + "\n"
    assert hand_written_clearance_problems(_tree(tmp_path, files)) == [
        "repositories/greedy.py: clearance compared by hand"
    ]


def test_hand_written_clearance_gate_reports_an_allowlist_row_whose_file_no_longer_compares(
    tmp_path: Path,
) -> None:
    files = {path: "x = a.rank <= b.rank\n" for path in HAND_WRITTEN_CLEARANCE_ALLOWLIST}
    files["services/feedback.py"] = "x = 1\n"
    assert hand_written_clearance_problems(_tree(tmp_path, files)) == [
        "services/feedback.py: stale allowlist row"
    ]


def _callers_tree(tmp_path: Path, extra: dict[str, str] | None = None) -> Path:
    get = "async def f(self):\n    return await self._vectors.get_document(t, d)\n"
    runner = "async def f(v):\n    await v.list_document_ids(t)\n"
    runner += "    await v.get_document_classification(t, d)\n"
    files = {
        "services/ingestion.py": get,
        "services/documents.py": get,
        "evals/runner.py": runner,
        "repositories/base.py": "def f(self):\n    return self.get_document(t, d)\n",
        **(extra or {}),
    }
    return _tree(tmp_path, files)


def test_unscoped_callers_gate_passes_the_exact_allowlist(tmp_path: Path) -> None:
    assert unscoped_read_caller_problems(_callers_tree(tmp_path)) == []


@pytest.mark.parametrize(
    "method", ["get_document", "get_document_classification", "list_document_ids"]
)
def test_unscoped_callers_gate_flags_a_new_caller(tmp_path: Path, method: str) -> None:
    root = _callers_tree(
        tmp_path, {"api/v1/peek.py": f"async def f(v):\n    await v.{method}(t)\n"}
    )
    assert unscoped_read_caller_problems(root) == [f"api/v1/peek.py: unscoped {method} call"]


def test_unscoped_callers_gate_flags_vector_count_but_not_str_count(tmp_path: Path) -> None:
    flagged = _callers_tree(
        tmp_path / "a", {"api/x.py": "async def f(self):\n    await self.vectors.count(t)\n"}
    )
    assert unscoped_read_caller_problems(flagged) == ["api/x.py: unscoped count call"]
    quiet = _callers_tree(tmp_path / "b", {"api/x.py": "def f(s):\n    return s.count('a')\n"})
    assert unscoped_read_caller_problems(quiet) == []


def test_unscoped_callers_gate_flags_a_new_method_on_an_allowlisted_file(tmp_path: Path) -> None:
    root = _callers_tree(
        tmp_path, {"services/documents.py": "async def f(v):\n    await v.list_document_ids(t)\n"}
    )
    assert unscoped_read_caller_problems(root) == [
        "services/documents.py: stale allowlist row for get_document",
        "services/documents.py: unscoped list_document_ids call",
    ]


def test_unscoped_callers_gate_reports_an_allowlist_row_with_no_call(tmp_path: Path) -> None:
    root = _callers_tree(tmp_path, {"evals/runner.py": "x = 1\n"})
    assert unscoped_read_caller_problems(root) == [
        "evals/runner.py: stale allowlist row for get_document_classification",
        "evals/runner.py: stale allowlist row for list_document_ids",
    ]


# --------------------------------------------------------------------------- the runtime guard

MODEL = "m"
DIM = 2
QUERY = (1.0, 0.0)
TERMS = (LexicalTerm(key="x", members=("x",)),)
PARAMS = Bm25Params(k1=1.2, b=0.75)
SCOPE_CALLS: dict[str, Callable[[InMemoryVectorRepository, object, str], object]] = {
    "search": lambda r, s, t: r.search(t, QUERY, embedding_model=MODEL, scope=s, top_k=3),
    "count_stale_embeddings": lambda r, s, t: r.count_stale_embeddings(
        t, embedding_model=MODEL, embedding_dim=DIM, scope=s
    ),
    "search_lexical": lambda r, s, t: r.search_lexical(
        t,
        TERMS,
        analyzer_version="a",
        embedding_model=MODEL,
        query_embedding=QUERY,
        scope=s,
        top_k=3,
        params=PARAMS,
    ),
    "search_identifiers": lambda r, s, t: r.search_identifiers(
        t,
        ["v"],
        analyzer_version="a",
        embedding_model=MODEL,
        query_embedding=QUERY,
        scope=s,
        top_k=3,
    ),
    "get_parent_blocks": lambda r, s, t: r.get_parent_blocks(t, [("d", "p")], scope=s),
    "count_stale_analyzer": lambda r, s, t: r.count_stale_analyzer(
        t, analyzer_version="a", embedding_model=MODEL, embedding_dim=DIM, scope=s
    ),
    "get_visible_document": lambda r, s, t: r.get_visible_document(t, "d", scope=s),
    "visible_doc_ids": lambda r, s, t: r.visible_doc_ids(t, ["d"], scope=s),
}


def test_the_guard_table_covers_every_scoped_vector_method() -> None:
    scoped = {
        name
        for name, member in inspect.getmembers(VectorRepository, inspect.isfunction)
        if "scope" in inspect.signature(member).parameters
    }
    assert scoped == set(SCOPE_CALLS)


@pytest.mark.parametrize("method", sorted(SCOPE_CALLS))
async def test_a_scope_argument_that_is_not_a_visibility_scope_is_refused(method: str) -> None:
    repo = InMemoryVectorRepository()
    for bad in (frozenset(Classification), None, "public", {"tenant_id": "t1"}):
        with pytest.raises(TypeError, match="VisibilityScope"):
            await SCOPE_CALLS[method](repo, bad, "t1")


@pytest.mark.parametrize("method", sorted(SCOPE_CALLS))
async def test_a_scope_minted_for_another_tenant_is_refused(method: str) -> None:
    repo = InMemoryVectorRepository()
    with pytest.raises(ValueError, match=r"InMemoryVectorRepository\.\w+: .*another tenant"):
        await SCOPE_CALLS[method](repo, scope_for("t2"), "t1")


@pytest.mark.parametrize("method", sorted(SCOPE_CALLS))
def test_every_scoped_method_of_the_memory_repository_carries_the_guard(method: str) -> None:
    assert getattr(getattr(InMemoryVectorRepository, method), GUARDED_MARKER, False)


# --------------------------------------------------------- attribute visibility, memory backend


def chunk(
    doc: str,
    classification: Classification = Classification.PUBLIC,
    *,
    tenant: str = "t1",
    text: str = "x",
    department: str | None = None,
    region: str | None = None,
    tags: frozenset[str] = frozenset(),
    parent_id: str | None = None,
    stamp: bool = True,
) -> ChunkRecord:
    return ChunkRecord(
        tenant_id=tenant,
        doc_id=doc,
        chunk_id=f"{doc}#00000",
        text=text,
        embedding=QUERY,
        classification=classification,
        embedding_model=MODEL,
        analyzer_version="a" if stamp else None,
        terms={"x": 1} if stamp else {},
        term_count=1 if stamp else None,
        parent_id=parent_id,
        department=department,
        region=region,
        tags=tags,
    )


async def put(repo: InMemoryVectorRepository, record: ChunkRecord, **kwargs) -> None:
    parents = kwargs.pop("parents", ())
    await repo.upsert_document(
        record.tenant_id,
        record.doc_id,
        [record],
        owner_user_id="o",
        source_name="s.txt",
        parents=parents,
    )


async def corpus() -> InMemoryVectorRepository:
    repo = InMemoryVectorRepository()
    await put(repo, chunk("open"))
    await put(repo, chunk("sales", department="sales"))
    await put(repo, chunk("emea", region="emea"))
    await put(repo, chunk("gated", tags=frozenset({"legal-hold"})))
    await put(repo, chunk("secret", Classification.RESTRICTED))
    return repo


CALLERS = {
    "plain": (Classification.INTERNAL, {}, {"open"}),
    "sales": (Classification.INTERNAL, {"departments": frozenset({"sales"})}, {"open", "sales"}),
    "emea": (Classification.INTERNAL, {"regions": frozenset({"emea"})}, {"open", "emea"}),
    "legal-hold": (Classification.INTERNAL, {"tags": frozenset({"legal-hold"})}, {"open", "gated"}),
    "everything": (
        Classification.RESTRICTED,
        {
            "departments": frozenset({"sales"}),
            "regions": frozenset({"emea"}),
            "tags": frozenset({"legal-hold"}),
        },
        {"open", "sales", "emea", "gated", "secret"},
    ),
}


@pytest.mark.parametrize("caller", sorted(CALLERS))
async def test_every_memory_read_returns_exactly_what_the_callers_scope_allows(caller: str) -> None:
    clearance, attributes, expected = CALLERS[caller]
    scope = scope_for("t1", clearance, **attributes)
    repo = await corpus()
    seen = {
        h.chunk.doc_id
        for h in await repo.search("t1", QUERY, embedding_model=MODEL, scope=scope, top_k=50)
    }
    lexical = {
        h.chunk.doc_id
        for h in await repo.search_lexical(
            "t1",
            TERMS,
            analyzer_version="a",
            embedding_model=MODEL,
            query_embedding=QUERY,
            scope=scope,
            top_k=50,
            params=PARAMS,
        )
    }
    everything = ["open", "sales", "emea", "gated", "secret", "missing"]
    assert seen == lexical == expected
    assert await repo.visible_doc_ids("t1", everything, scope=scope) == frozenset(expected)
    for doc in everything:
        found = await repo.get_visible_document("t1", doc, scope=scope)
        assert (found is not None) == (doc in expected)
    # a document the caller cannot read is not counted as stale either
    stale = await repo.count_stale_embeddings(
        "t1", embedding_model="other", embedding_dim=DIM, scope=scope
    )
    assert stale == len(expected)


async def test_bm25_scores_do_not_move_when_a_document_hidden_by_an_attribute_is_added() -> None:
    plain = scope_for("t1", Classification.INTERNAL)
    before = InMemoryVectorRepository()
    await put(before, chunk("open", text="x"))
    after = InMemoryVectorRepository()
    await put(after, chunk("open", text="x"))
    for hidden in (
        chunk("h1", department="sales"),
        chunk("h2", region="emea"),
        chunk("h3", tags=frozenset({"legal-hold"})),
    ):
        await put(after, hidden)

    def search(repo: InMemoryVectorRepository):
        return repo.search_lexical(
            "t1",
            TERMS,
            analyzer_version="a",
            embedding_model=MODEL,
            query_embedding=QUERY,
            scope=plain,
            top_k=10,
            params=PARAMS,
        )

    assert [(h.chunk.chunk_id, h.score) for h in await search(before)] == [
        (h.chunk.chunk_id, h.score) for h in await search(after)
    ]


async def test_a_document_carries_its_attributes_and_a_search_hit_does_too() -> None:
    repo = InMemoryVectorRepository()
    await put(repo, chunk("d", department="sales", tags=frozenset({"legal-hold"})))
    info = await repo.get_document("t1", "d")
    assert (info.department, info.region, info.tags) == ("sales", None, frozenset({"legal-hold"}))
    scope = scope_for("t1", departments=frozenset({"sales"}), tags=frozenset({"legal-hold"}))
    (hit,) = await repo.search("t1", QUERY, embedding_model=MODEL, scope=scope, top_k=5)
    assert (hit.chunk.department, hit.chunk.tags) == ("sales", frozenset({"legal-hold"}))


async def test_chunks_of_one_document_must_agree_on_attributes() -> None:
    repo = InMemoryVectorRepository()
    two = [chunk("d", department="sales"), _second("d")]
    with pytest.raises(ValueError, match="share department, region and tags"):
        await repo.upsert_document("t1", "d", two, owner_user_id="o", source_name="s.txt")
    assert await repo.count("t1") == 0


def _second(doc: str) -> ChunkRecord:
    base = chunk(doc)
    return ChunkRecord(
        tenant_id=base.tenant_id,
        doc_id=doc,
        chunk_id=f"{doc}#00001",
        text="x",
        embedding=QUERY,
        classification=base.classification,
        embedding_model=MODEL,
        analyzer_version="a",
        terms={"x": 1},
        term_count=1,
    )


@pytest.mark.parametrize("bad", ["Sales", "has space", "", "x" * 65])
async def test_a_malformed_attribute_value_is_refused_at_upsert(bad: str) -> None:
    repo = InMemoryVectorRepository()
    with pytest.raises(ValueError):
        await put(repo, chunk("d", department=bad))
    assert await repo.count("t1") == 0


# ------------------------------------------------------------------------- the verify stage


def _candidate(record: ChunkRecord) -> Candidate:
    return Candidate(
        chunk=record, dense_score=1.0, leg_ranks={"dense": 1}, leg_scores={"dense": 1.0}
    )


def _request(scope) -> RetrievalRequest:
    return RetrievalRequest(
        tenant_id="t1", scope=scope, question="q", top_k=5, config=BASELINE_DENSE
    )


def test_verify_drops_a_candidate_the_scope_does_not_allow_by_any_attribute_and_counts_it() -> None:
    scope = scope_for("t1", Classification.INTERNAL, departments=frozenset({"sales"}))
    candidates = [
        _candidate(chunk("ok", department="sales")),
        _candidate(chunk("wrong-dept", department="hr")),
        _candidate(chunk("wrong-region", region="emea")),
        _candidate(chunk("gated", tags=frozenset({"legal-hold"}))),
        _candidate(chunk("too-high", Classification.RESTRICTED)),
        _candidate(chunk("other-tenant", tenant="t2")),
    ]
    result = PermissionFilter().apply(_request(scope), candidates)
    assert [c.chunk.doc_id for c in result.kept] == ["ok"]
    assert result.dropped == {"classification": 4, "tenant": 1}


def test_a_request_refuses_a_scope_from_another_tenant() -> None:
    with pytest.raises(ValueError, match="another tenant"):
        _request(scope_for("t2"))


def test_the_scope_helper_matches_the_legacy_classification_set() -> None:
    allowed = frozenset({Classification.PUBLIC, Classification.INTERNAL})
    scope = scope_allowing("t1", allowed)
    assert {c for c in Classification if scope.allows(DocAttributes(c))} == allowed
