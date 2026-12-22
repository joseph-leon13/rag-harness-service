"""Class gates G1 to G4, G10 to G12 (ADR 0002): models are reached only via the seam.

THIS IS A TRIPWIRE, NOT A PROOF. It catches accidents and new, unreviewed imports. The guarantee
that the service cannot reach a model except through the Gateway is PHYSICAL: the provider keys live
only in the Gateway container, the `app` service holds no provider secret, and the compose gates
(G5) pin both. Code that slipped past every rule here would still have nothing to authenticate with.

Every gate is a function over a ROOT DIRECTORY (or text blobs), so a test proves it by writing the
violation into a temporary tree. The real tree is `src/rag_harness_service`.

What carries the static claim, and what only explains it:
- G10, the IMPORT ALLOWLIST (`IMPORT_ALLOWLIST`), bounds what the package may import. Every module
  it imports (absolute, relative, function-level, `TYPE_CHECKING`, `try`) is one reviewed row, with
  the files that may import it where that matters. An import that is not a row fails, as does a row
  no file uses any more, so the table is pinned both ways. Network, process, TLS, XML-RPC,
  `importlib` and `pkgutil` modules are not rows: nobody enumerates "everything that can open a
  connection"; the question is only "was this import reviewed".
- G12 closes re-export through our own modules as a class: reading a name from an internal module
  that only IMPORTS it (`config.os`, `bootstrap.sys`, `container.GatewayModelProvider`) is a
  violation, because the module that DEFINES a name is the only one it may be read from. Allowlist
  rows then apply to the importing module. A name cannot be borrowed through an import or an
  attribute read of another module; a module OBJECT passed along as a value is not followed (see
  the limits).
- G11 pins the seam: only `container.py` imports `GatewayModelProvider` from `gateway/client.py`.
- G1 and G2 (`G1_IMPORTS`, `G2_IMPORTS`, the client and dynamic-name tables) are the NAMED layer:
  they say why a given import is wrong. They are not the guarantee.
- G3 scans literals and the environment; G4 scans the dependency set.

What the scan does to code it cannot follow: it bans it. `eval`, `exec`, `compile`, `__import__`,
`vars`, `globals`, `locals` (any bare reference), star imports, `__dict__` and friends,
`sys.modules`, and `getattr`/`setattr` with a computed name on an imported module are violations
outright; the allowlist excludes `importlib`, `pkgutil`, `operator`, `builtins` and `runpy`.

STATED LIMITS (not fixed, on purpose):
- Free rows have an attribute surface the scan does not model: `asyncio` loop, stream and subprocess
  methods, `logging.handlers.SocketHandler`, `logging.config.dictConfig`, `yaml.unsafe_load` and
  `UnsafeLoader`, `jwt.PyJWKClient`, `types.CodeType` and `FunctionType`, `inspect` and `sys`
  frames, `typing.ForwardRef`.
- Database drivers (`psycopg`, `sqlalchemy`, `psycopg_pool`) can be pointed at any host by a DSN.
- The alias map is flow-insensitive (`from re import compile as eval` is a Name the scan sees as
  `re.compile`), and `getattr` on a non-module object, literal or computed, is not followed.
- Alias tracking follows only `import` forms and plain `name = <chain>` assignments. A module
  object that flows through any other value is not followed: an annotated assignment, tuple
  unpacking, a walrus, a loop variable, a parameter default, a call result or a container
  (`inspect.getmodule(...)`, `copy.copy(config)`, `[config][0]`).
- A host or variable name built at run time (`.format`, `%`, `"".join`, decoded, read from a file)
  is invisible. Variable names that merely look like provider variables are flagged (a false
  positive by design: rename them).
- Whether `from x import y` names a module uses `importlib.util.find_spec` in the installed
  environment; anything not importable there is treated as a member of `x`.
- `lint-imports` (contract C3) mirrors G1 but is not run by the test suite; run it as a command.
- A static scan cannot see a dependency that opens sockets by itself.
"""

import ast
import importlib.util
import re
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src" / "rag_harness_service"
PACKAGE = "rag_harness_service"


def in_package(module: str) -> bool:
    """The package or a module inside it; a name that merely starts alike is third-party."""
    return module == PACKAGE or module.startswith(PACKAGE + ".")


# Files that may touch a model SDK, a socket or a provider variable. Explicit files, no globs.
CLIENT = "gateway/client.py"
PREFLIGHT = "gateway/preflight.py"
BOOTSTRAP = "gateway/bootstrap.py"
# The eval dataset downloader is the one non-Gateway network client (public BEIR archives).
EVAL_DATASETS = "evals/datasets/cache.py"
# The eval host builds the same GatewayModelProvider as the service (no FastAPI container), and
# keeps the embedding cache (stdlib sqlite3, a local file) in one file.
EVAL_ENVIRONMENT = "evals/environment.py"
EVAL_EMBEDDING_CACHE = "evals/embedding_cache.py"
TRACING_GUARD = "core/tracing_guard.py"
CONFIG = "core/config.py"
# OpenTelemetry: providers, exporters and metrics live in TELEMETRY; spans (the only place a span
# gets attributes, sanitized there) in OBSERVABILITY; library instrumentation is applied where the
# instrumented clients are built.
TELEMETRY = "core/telemetry.py"
OBSERVABILITY = "core/observability.py"
CONTAINER = "container.py"
NONE: frozenset[str] = frozenset()

# G1: provider SDKs and local model libraries -> files allowed to import them.
G1_IMPORTS: dict[str, frozenset[str]] = {
    "openai": frozenset({CLIENT}),
    "langchain_openai": frozenset({CLIENT}),
    "langsmith": frozenset({TRACING_GUARD}),
    "litellm": NONE,
    "boto3": NONE,
    "botocore": NONE,
    "anthropic": NONE,
    "langchain_anthropic": NONE,
    "langchain_aws": NONE,
    "google.genai": NONE,
    "google.generativeai": NONE,
    "cohere": NONE,
    "mistralai": NONE,
    "sentence_transformers": NONE,
    "torch": NONE,
    "transformers": NONE,
}
# G2: anything that can open a connection or a process -> files allowed to import or call it.
G2_IMPORTS: dict[str, frozenset[str]] = {
    "httpx": frozenset({CLIENT, PREFLIGHT, BOOTSTRAP, EVAL_DATASETS}),
    "httpx2": NONE,
    "requests": NONE,
    "urllib3": NONE,
    "aiohttp": NONE,
    "urllib.request": NONE,
    "http.client": NONE,
    "socket": NONE,
    "websockets": NONE,
    "ftplib": NONE,
    "smtplib": NONE,
    "asyncio.open_connection": NONE,
    "asyncio.open_unix_connection": NONE,
    "asyncio.start_server": NONE,
    "asyncio.start_unix_server": NONE,
    "asyncio.create_subprocess_exec": NONE,
    "asyncio.create_subprocess_shell": NONE,
}
# G2: process spawning through `os` (a row of the allowlist, so named here); prefix match.
PROCESS_NAMES: tuple[str, ...] = (
    "os.system",
    "os.popen",
    "os.exec",
    "os.spawn",
    "os.posix_spawn",
    "os.fork",
)
# G1: direct construction of a model client, by the last component of the resolved name.
MODEL_CLIENT_NAMES: frozenset[str] = frozenset(
    {
        "ChatOpenAI",
        "OpenAIEmbeddings",
        "AzureChatOpenAI",
        "AzureOpenAIEmbeddings",
        "AsyncOpenAI",
        "OpenAI",
        "AsyncAzureOpenAI",
        "AzureOpenAI",
        "ChatAnthropic",
        "Anthropic",
        "AsyncAnthropic",
        "DefaultHttpxClient",
        "DefaultAsyncHttpxClient",
    }
)
MODEL_CLIENT_ALLOWED = frozenset({CLIENT})
# G2: HTTP client classes (the dotted name must resolve to one of these).
HTTP_CLIENT_NAMES: frozenset[str] = frozenset(
    {"httpx.AsyncClient", "httpx.Client", "httpx2.AsyncClient", "httpx2.Client"}
)
# G1: calls a scanner cannot follow -> forbidden; nobody is allowed to use them.
DYNAMIC_CALLS: frozenset[str] = frozenset(
    {
        "__import__",
        "exec",
        "eval",
        "compile",
        "builtins.__import__",
        "builtins.exec",
        "builtins.eval",
        "builtins.compile",
        "importlib.import_module",
        "importlib.__import__",
        "importlib.util.module_from_spec",
        "importlib.util.spec_from_file_location",
        "runpy.run_module",
        "runpy.run_path",
        "pkgutil.resolve_name",
        "operator.attrgetter",
    }
)
# G1: any bare reference (not only a call) to these names, e.g. `f = eval`, `map(exec, xs)`.
DYNAMIC_BARE_NAMES: frozenset[str] = frozenset(
    {"eval", "exec", "compile", "__import__", "vars", "globals", "locals"}
)
# `vars(cls)` walks a class body in NulRejectingRepository.__init_subclass__ (one reviewed use).
DYNAMIC_BARE_ALLOWED: dict[str, frozenset[str]] = {"vars": frozenset({"core/text.py"})}
DYNAMIC_NAMES: frozenset[str] = frozenset(
    {"sys.modules", "sys.meta_path", "sys.path_hooks", "sys.path", "__builtins__"}
)
# Attribute names that reach the interpreter's internals, on anything.
DYNAMIC_ATTRIBUTES: frozenset[str] = frozenset(
    {"__dict__", "__globals__", "__builtins__", "__subclasses__", "__code__", "__loader__"}
)

# G3
PROVIDER_HOSTS: tuple[str, ...] = (
    "api.openai.com",
    "amazonaws.com",
    "api.anthropic.com",
    "googleapis.com",
    "openrouter.ai",
    "api.cohere",
    "api.mistral.ai",
    "api.groq.com",
    "openai.azure.com",
    "cognitiveservices.azure.com",
    "api.deepseek.com",
    "fireworks.ai",
    "huggingface.co",
    "api.x.ai",
    "voyageai.com",
)
PROVIDER_ENV_PREFIXES: tuple[str, ...] = (
    "OPENAI_",
    "ANTHROPIC_",
    "AWS_",
    "LANGCHAIN_",
    "LANGSMITH_",
)
# Whole-name literals (`OPENAI_API_KEY`, `openai_`, `Aws_Region`), case-insensitive on purpose.
# `.match` anchors them at the start.
# A bare `OPENAI` matches too: it is a valid `env_prefix`.
PROVIDER_ENV_RE = re.compile(
    r"(openai|anthropic|aws|langchain|langsmith)(_[a-z0-9_]*)?$", re.IGNORECASE
)
# settings reads the environment generically (its removed-names refusal); the tracing guard names
# the LangChain/LangSmith switches it forces off.
ENV_ALLOWED = frozenset({CONFIG, TRACING_GUARD})

# `from os import path`: `os.path` is a plain attribute of `os` (a module in name only), so the
# import is a member of `os` and follows its row. Pinned literally by the tests.
MEMBER_NOT_MODULE: frozenset[str] = frozenset({"os.path"})

# G11: the seam module and who may import which name from it.
CLIENT_MODULE = f"{PACKAGE}.gateway.client"
CLIENT_IMPORTERS = frozenset({"container.py", EVAL_ENVIRONMENT})
CLIENT_PUBLIC_NAMES = frozenset({"GatewayModelProvider"})

# G10: the import allowlist. Key = exact dotted module as imported; value = files that may import
# it, or ANYWHERE. Reviewed deliberately: add a row only after asking why the package needs it.
ANYWHERE: frozenset[str] | None = None
IMPORT_ALLOWLIST: dict[str, frozenset[str] | None] = {
    "__future__": ANYWHERE,
    "abc": ANYWHERE,
    "alembic.command": ANYWHERE,
    "alembic.config": ANYWHERE,
    "alembic.context": ANYWHERE,
    "alembic.op": ANYWHERE,
    "alembic.script": ANYWHERE,
    "alembic.util.exc": ANYWHERE,
    "argparse": ANYWHERE,
    "asyncio": ANYWHERE,
    "collections": ANYWHERE,
    "collections.abc": ANYWHERE,
    "contextlib": ANYWHERE,
    "contextvars": ANYWHERE,
    "copy": ANYWHERE,
    "dataclasses": ANYWHERE,
    "datetime": ANYWHERE,
    "enum": ANYWHERE,
    "fastapi": ANYWHERE,
    "fastapi.exceptions": ANYWHERE,
    "fastapi.responses": ANYWHERE,
    "fastapi.security": ANYWHERE,
    "csv": frozenset({"pipelines/ingestion/table_chunker.py"}),
    "functools": ANYWHERE,
    "gzip": frozenset({"evals/runs/storage.py"}),
    "hashlib": ANYWHERE,
    "httpx": G2_IMPORTS["httpx"],
    "importlib.resources": frozenset({"migrations/versioning.py", "domain_profile/loader.py"}),
    "inspect": ANYWHERE,
    "io": ANYWHERE,
    "ipaddress": ANYWHERE,
    "itertools": ANYWHERE,
    "json": ANYWHERE,
    "jwt": ANYWHERE,
    "langchain_core.embeddings": ANYWHERE,
    "langchain_core.language_models.chat_models": ANYWHERE,
    "langchain_core.messages": ANYWHERE,
    "langchain_core.runnables": ANYWHERE,
    "langchain_openai": G1_IMPORTS["langchain_openai"],
    "langchain_text_splitters": ANYWHERE,
    "langgraph.checkpoint.base": ANYWHERE,
    "langgraph.checkpoint.memory": ANYWHERE,
    "langgraph.checkpoint.postgres": ANYWHERE,
    "langgraph.checkpoint.postgres.aio": ANYWHERE,
    "langgraph.checkpoint.serde.jsonplus": ANYWHERE,
    "langgraph.graph": ANYWHERE,
    "langgraph.graph.message": ANYWHERE,
    "langgraph.graph.state": ANYWHERE,
    "langgraph.runtime": ANYWHERE,
    "langgraph.types": ANYWHERE,
    "langsmith": G1_IMPORTS["langsmith"],
    "logging": ANYWHERE,
    "math": ANYWHERE,
    "numpy": ANYWHERE,
    "openai": G1_IMPORTS["openai"],
    # OpenTelemetry, confined: a span attribute can only be set through the sanitizing helper.
    "opentelemetry.context": frozenset({OBSERVABILITY}),
    "opentelemetry.exporter.otlp.proto.http.metric_exporter": frozenset({TELEMETRY}),
    "opentelemetry.exporter.otlp.proto.http.trace_exporter": frozenset({TELEMETRY}),
    "opentelemetry.instrumentation.httpx": frozenset({CLIENT}),
    "opentelemetry.instrumentation.psycopg": frozenset({CONTAINER}),
    "opentelemetry.metrics": frozenset({TELEMETRY}),
    "opentelemetry.sdk.metrics": frozenset({TELEMETRY}),
    "opentelemetry.sdk.metrics.export": frozenset({TELEMETRY}),
    "opentelemetry.sdk.metrics.view": frozenset({TELEMETRY}),
    "opentelemetry.sdk.resources": frozenset({TELEMETRY}),
    "opentelemetry.sdk.trace": frozenset({TELEMETRY}),
    "opentelemetry.sdk.trace.export": frozenset({TELEMETRY}),
    "opentelemetry.trace": frozenset({OBSERVABILITY, TELEMETRY}),
    "os": frozenset({CONFIG, TRACING_GUARD, BOOTSTRAP}),
    "pathlib": ANYWHERE,
    "platform": frozenset({EVAL_ENVIRONMENT}),
    "pgvector": ANYWHERE,
    "pgvector.psycopg": ANYWHERE,
    "pgvector.sqlalchemy": ANYWHERE,
    "posixpath": ANYWHERE,
    "psycopg": ANYWHERE,
    "psycopg.conninfo": ANYWHERE,
    "psycopg.errors": ANYWHERE,
    "psycopg.rows": ANYWHERE,
    "psycopg.types.json": ANYWHERE,
    "psycopg_pool": ANYWHERE,
    "pydantic": ANYWHERE,
    "pydantic_settings": ANYWHERE,
    "pypdf": ANYWHERE,
    "pypdf.errors": ANYWHERE,
    "random": ANYWHERE,
    "re": ANYWHERE,
    "sqlalchemy": ANYWHERE,
    "snowballstemmer": frozenset({"retrieval/lexical/analyzer.py"}),
    "sqlite3": frozenset({EVAL_EMBEDDING_CACHE}),
    "sqlalchemy.dialects.postgresql": ANYWHERE,
    "sqlalchemy.exc": ANYWHERE,
    "sqlalchemy.pool": ANYWHERE,
    "starlette.exceptions": ANYWHERE,
    "sys": frozenset({BOOTSTRAP, "migrations/cli.py"}),
    "time": ANYWHERE,
    "types": ANYWHERE,
    "typing": ANYWHERE,
    "unicodedata": ANYWHERE,
    "urllib.parse": ANYWHERE,
    "uuid": ANYWHERE,
    "weakref": ANYWHERE,
    "yaml": ANYWHERE,
    "zipfile": frozenset({EVAL_DATASETS}),
    "zlib": frozenset({EVAL_DATASETS}),
}

# G4
FORBIDDEN_DEPENDENCIES: frozenset[str] = frozenset(
    {
        "litellm",
        "boto3",
        "botocore",
        "langchain-aws",
        "anthropic",
        "langchain-anthropic",
        "google-genai",
        "google-generativeai",
        "cohere",
        "langchain-cohere",
        "mistralai",
        "sentence-transformers",
        "torch",
        "transformers",
    }
)

_PROVIDER_ENV_FIELD_RE = re.compile(r"(openai|anthropic|aws|langchain|langsmith)_", re.IGNORECASE)


@dataclass(frozen=True)
class Violation:
    rule: str
    path: str
    line: int
    message: str

    def __str__(self) -> str:
        return f"{self.rule} {self.path}:{self.line}: {self.message}"


@dataclass(frozen=True)
class ImportRef:
    """One module an import statement reaches (absolute dotted name), for the allowlist and G11."""

    path: str
    line: int
    module: str  # the module imported, or `base.name` when `name` is itself a module
    base: str  # the module named in the statement (resolved for relative imports)
    name: str | None  # the imported member for `from base import name`


def _under(name: str, root: str) -> bool:
    return name == root or name.startswith(root + ".")


def _table_hit(name: str, table: dict[str, frozenset[str]]) -> tuple[str, frozenset[str]] | None:
    for root, allowed in table.items():
        if _under(name, root):
            return root, allowed
    return None


@cache
def _is_external_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:  # noqa: BLE001 - not a package, not installed, or a broken parent: not a module
        return False


def _module_file(root: Path, name: str) -> Path | None:
    """The file of the internal module `name` under `root`, or None."""
    path = root.joinpath(*name.split(".")[1:])
    for candidate in (path.with_suffix(".py"), path / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


@cache
def _surface(path: str, mtime_ns: int, size: int) -> tuple[frozenset[str], frozenset[str]]:
    """(names a module DEFINES, names it only binds by import), at module level."""
    del mtime_ns, size  # part of the cache key: an edited file is parsed again
    defined: set[str] = set()
    imported: set[str] = set()

    def visit(body: list[ast.stmt]) -> None:
        for node in body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                defined.add(node.name)
            elif isinstance(node, ast.Assign | ast.AnnAssign | ast.AugAssign):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    defined.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
            elif isinstance(node, ast.Import):
                imported.update((a.asname or a.name.split(".")[0]) for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.update((a.asname or a.name) for a in node.names)
            else:  # if / try / with / for / while at module level: their bodies bind module names
                for field in ("body", "orelse", "finalbody"):
                    visit(getattr(node, field, []))
                for handler in getattr(node, "handlers", []):
                    visit(handler.body)

    try:
        visit(ast.parse(Path(path).read_bytes()).body)
    except SyntaxError:
        pass  # reported as a parse failure by the scan itself
    return frozenset(defined), frozenset(imported)


def reexported(root: Path, module: str, name: str) -> bool:
    """True when internal `module` only IMPORTS `name` (it does not define it)."""
    file = _module_file(root, module)
    if file is None:
        return False
    stat = file.stat()
    defined, imported = _surface(str(file), stat.st_mtime_ns, stat.st_size)
    return name in imported and name not in defined


def _is_internal_module(root: Path, name: str) -> bool:
    return _module_file(root, name) is not None


def _absolute_base(relpath: str, level: int, module: str | None) -> str:
    if not level:
        return module or ""
    package = [PACKAGE, *relpath.split("/")[:-1]]
    kept = package[: len(package) - (level - 1)]
    return ".".join([*kept, *([module] if module else [])])


def _imports_of(root: Path, relpath: str, tree: ast.Module) -> Iterator[ImportRef]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield ImportRef(relpath, node.lineno, alias.name, alias.name, None)
        elif isinstance(node, ast.ImportFrom):
            base = _absolute_base(relpath, node.level, node.module)
            for alias in node.names:
                joined = f"{base}.{alias.name}"
                internal = in_package(base)
                is_module = joined not in MEMBER_NOT_MODULE and (
                    _is_internal_module(root, joined) if internal else _is_external_module(joined)
                )
                yield ImportRef(
                    relpath, node.lineno, joined if is_module else base, base, alias.name
                )


class _Module:
    """One parsed module: alias map, parent map, and the per-module checks."""

    def __init__(self, relpath: str, tree: ast.Module, root: Path) -> None:
        self.relpath = relpath
        self.tree = tree
        self.root = root
        self.found: list[Violation] = []
        self.parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                self.parents[child] = parent
        self.refs = list(_imports_of(root, relpath, tree))
        self.aliases: dict[str, str] = {}
        self._collect_aliases()
        self._collect_rebinding()
        self._flagged_roots: set[str] = set()
        self._docstrings = {
            id(node.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        }

    def add(self, rule: str, node: ast.AST, message: str) -> None:
        self.found.append(Violation(rule, self.relpath, getattr(node, "lineno", 0), message))

    # ---- alias resolution -------------------------------------------------------------------

    def _collect_aliases(self) -> None:
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.asname:
                        self.aliases[alias.asname] = alias.name
                    else:
                        head = alias.name.split(".")[0]
                        self.aliases[head] = head
            elif isinstance(node, ast.ImportFrom):
                base = _absolute_base(self.relpath, node.level, node.module)
                for alias in node.names:
                    self.aliases[alias.asname or alias.name] = f"{base}.{alias.name}"

    def _collect_rebinding(self) -> None:
        # `client = openai`, `env = os.environ`; two passes cover a short chain in any order
        for _ in range(2):
            for node in ast.walk(self.tree):
                if (
                    isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                ):
                    resolved = self.resolve(node.value)
                    if resolved and self._leftmost(node.value) in self.aliases:
                        self.aliases[node.targets[0].id] = resolved

    @staticmethod
    def _leftmost(node: ast.AST) -> str | None:
        while isinstance(node, ast.Attribute):
            node = node.value
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Call) and node.args:
            return _Module._leftmost(node.args[0])
        return None

    def resolve(self, node: ast.AST) -> str | None:
        """Dotted origin of a Name / Attribute chain / `getattr(x, "literal")`, else None."""
        if isinstance(node, ast.Name):
            return self.aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            inner = self.resolve(node.value)
            return f"{inner}.{node.attr}" if inner else None
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            inner = self.resolve(node.args[0])
            return f"{inner}.{node.args[1].value}" if inner else None
        return None

    def _is_top_chain(self, node: ast.AST) -> bool:
        parent = self.parents.get(node)
        return not (isinstance(parent, ast.Attribute) and parent.value is node)

    # ---- the checks -------------------------------------------------------------------------

    def run(self) -> list[Violation]:
        for ref in self.refs:
            self._import(ref)
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
                self.add("G1", node, "star import: names it brings in cannot be scanned")
            if isinstance(node, ast.Name | ast.Attribute | ast.Call) and self._is_top_chain(node):
                self._chain(node)
            if isinstance(node, ast.Name):
                self._bare_name(node)
            if isinstance(node, ast.Attribute) and node.attr in DYNAMIC_ATTRIBUTES:
                self.add("G1", node, f"uses .{node.attr}: it reaches interpreter internals")
            if isinstance(node, ast.Call):
                self._call(node)
            if isinstance(node, ast.Constant | ast.BinOp):
                self._literal(node)
            if isinstance(node, ast.Assign | ast.AnnAssign):
                self._declared_names(node)
        return self.found

    def _check_name(self, node: ast.AST, name: str, how: str) -> None:
        for rule, table in (("G1", G1_IMPORTS), ("G2", G2_IMPORTS)):
            hit = _table_hit(name, table)
            if hit and self.relpath not in hit[1]:
                if how == "imports" or hit[0] not in self._flagged_roots:
                    self.add(rule, node, f"{how} {name} (only {sorted(hit[1]) or 'nobody'} may)")
                self._flagged_roots.add(hit[0])
        if (
            name.rsplit(".", 1)[-1] in MODEL_CLIENT_NAMES
            and self.relpath not in MODEL_CLIENT_ALLOWED
        ):
            self.add("G1", node, f"{how} the model client {name}; only {CLIENT} may build one")
        if name in HTTP_CLIENT_NAMES and self.relpath not in G2_IMPORTS["httpx"]:
            self.add("G2", node, f"{how} the HTTP client {name}")
        if name.startswith(PROCESS_NAMES):
            self.add("G2", node, f"{how} {name}: spawning a process is not part of this service")

    def _import(self, ref: ImportRef) -> None:
        node = ast.Constant(value=None, lineno=ref.line)
        # `from a import b` is checked as `a.b`: a deny row, a model-client name or a module
        # re-exported through the seam (`from ...gateway.client import httpx`) all show in it
        self._check_name(node, f"{ref.base}.{ref.name}" if ref.name else ref.base, "imports")
        if ref.name and ref.module == ref.base and in_package(ref.base):
            self._reexport(node, ref.base, ref.name, "imports")
        if not in_package(ref.module):
            self._allowlist(node, ref)
        self._client_seam(node, ref)

    def _reexport(self, node: ast.AST, module: str, name: str, how: str) -> None:
        if reexported(self.root, module, name):
            self.add(
                "G12",
                node,
                f"{how} {module}.{name}, but {module} only imports it: read it from the module "
                "that defines it (that module's allowance is the one that applies)",
            )

    def _chain_reexport(self, node: ast.AST, resolved: str) -> None:
        parts = resolved.split(".")
        for size in range(len(parts) - 1, 1, -1):  # the longest internal module prefix
            if parts[0] == PACKAGE and _module_file(self.root, ".".join(parts[:size])):
                self._reexport(node, ".".join(parts[:size]), parts[size], "references")
                return

    def _allowlist(self, node: ast.AST, ref: ImportRef) -> None:
        if ref.module not in IMPORT_ALLOWLIST:
            self.add(
                "G10",
                node,
                f"imports {ref.module}, which is not on IMPORT_ALLOWLIST: review it and add a row "
                "(with the importer files) deliberately",
            )
            return
        files = IMPORT_ALLOWLIST[ref.module]
        if files is not None and self.relpath not in files:
            self.add(
                "G10",
                node,
                f"imports {ref.module}, allowed only in {sorted(files)}: review the importer and "
                "extend that row deliberately",
            )

    def _client_seam(self, node: ast.AST, ref: ImportRef) -> None:
        # `from x import client`; a plain `import x.client` is caught below
        if ref.module == CLIENT_MODULE and ref.module != ref.base:
            self.add("G11", node, f"imports the seam module {CLIENT_MODULE}; import its class only")
        elif ref.base == CLIENT_MODULE and (
            self.relpath not in CLIENT_IMPORTERS or ref.name not in CLIENT_PUBLIC_NAMES
        ):
            self.add(
                "G11",
                node,
                f"imports {ref.name or 'the module'} from the seam; only "
                f"{sorted(CLIENT_IMPORTERS)} may import {sorted(CLIENT_PUBLIC_NAMES)}",
            )

    def _chain(self, node: ast.AST) -> None:
        resolved = self.resolve(node)
        if not resolved:
            return
        if not isinstance(node, ast.Name):  # a bare Name is covered by its import
            self._check_name(node, resolved, "references")
        elif resolved == node.id and resolved in MODEL_CLIENT_NAMES:
            if self.relpath not in MODEL_CLIENT_ALLOWED:
                self.add("G1", node, f"references the model client {resolved}")
        if resolved in DYNAMIC_NAMES:
            self.add("G1", node, f"uses {resolved}: a scanner cannot follow it")
        if not isinstance(node, ast.Name):
            self._chain_reexport(node, resolved)
            seam_member = resolved.removeprefix(CLIENT_MODULE + ".").split(".")[0]
            if resolved.startswith(CLIENT_MODULE + ".") and (
                self.relpath not in CLIENT_IMPORTERS or seam_member not in CLIENT_PUBLIC_NAMES
            ):
                self.add("G11", node, f"reaches into the seam module: {resolved}")
        self._environment(node, resolved)

    def _bare_name(self, node: ast.Name) -> None:
        if node.id not in DYNAMIC_BARE_NAMES or node.id in self.aliases:
            return
        if self.relpath in DYNAMIC_BARE_ALLOWED.get(node.id, NONE):
            return
        self.add("G1", node, f"references {node.id}: a scanner cannot follow it")

    def _call(self, node: ast.Call) -> None:
        resolved = self.resolve(node.func)
        if resolved in DYNAMIC_CALLS:
            self.add("G1", node, f"calls {resolved}: a scanner cannot follow it")
        if (
            isinstance(node.func, ast.Name)
            and node.func.id in {"getattr", "setattr"}
            and len(node.args) >= 2
            and self._leftmost(node.args[0]) in self.aliases
            and not (
                node.func.id == "getattr"
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
            )
        ):
            self.add("G1", node, f"{node.func.id} with a computed name on an imported module")

    # ---- G3: environment, names and literals ----------------------------------------------------

    def _environment(self, node: ast.AST, resolved: str) -> None:
        if self.relpath in ENV_ALLOWED:
            return
        if not (
            _under(resolved, "os.environ")
            or _under(resolved, "os.environb")
            or resolved in {"os.getenv", "os.getenvb", "os.putenv", "os.unsetenv"}
        ):
            return
        key = self._env_key(node, resolved)
        if key is None:
            self.add("G3", node, f"reads the environment without a literal name ({resolved})")
        elif key.upper().startswith(PROVIDER_ENV_PREFIXES):
            self.add("G3", node, f"reads the provider variable {key}")

    def _env_key(self, node: ast.AST, resolved: str) -> str | None:
        """The literal variable name an environment access uses; None when it is not literal."""
        parent = self.parents.get(node)
        key: ast.AST | None = None
        if resolved in {"os.environ", "os.environb"}:
            if isinstance(parent, ast.Subscript) and parent.value is node:
                key = parent.slice
            elif isinstance(parent, ast.Compare) and node in parent.comparators:
                key = parent.left
        elif isinstance(parent, ast.Call) and parent.func is node and parent.args:
            if resolved in {"os.getenv", "os.getenvb", "os.putenv", "os.unsetenv"} or (
                resolved.rsplit(".", 1)[-1] in {"get", "setdefault", "pop"}
                and resolved.startswith(("os.environ.", "os.environb."))
            ):
                key = parent.args[0]
        if isinstance(key, ast.Constant) and isinstance(key.value, str | bytes):
            return key.value.decode("latin-1") if isinstance(key.value, bytes) else key.value
        return None

    def _declared_names(self, node: ast.Assign | ast.AnnAssign) -> None:
        # a settings field or module constant named like a provider variable (`openai_api_key`)
        if self.relpath in ENV_ALLOWED:
            return
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if isinstance(target, ast.Name) and _PROVIDER_ENV_FIELD_RE.match(target.id):
                self.add("G3", node, f"declares {target.id}: named like a provider variable")

    def _literal(self, node: ast.AST) -> None:
        if id(node) in self._docstrings:
            return
        text = _fold(node)
        if text is None:
            return
        lowered = text.casefold()
        for host in PROVIDER_HOSTS:
            if host in lowered:
                self.add("G3", node, f"provider host literal {host!r}")
        if self.relpath not in ENV_ALLOWED and PROVIDER_ENV_RE.match(text):
            self.add("G3", node, f"provider variable-name literal {text!r}")


def _fold(node: ast.AST) -> str | None:
    """The string a constant expression evaluates to (literals and `+` concatenation).

    f-string pieces are plain Constants, each scanned on its own; an interpolated value is unknown.
    """
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            return node.value
        if isinstance(node.value, bytes):
            return node.value.decode("latin-1")
        return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _fold(node.left), _fold(node.right)
        return left + right if left is not None and right is not None else None
    return None


def _python_files(root: Path) -> Iterator[Path]:
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" not in path.parts:
            yield path


def _parsed(root: Path) -> Iterator[tuple[str, ast.Module | Violation]]:
    for path in _python_files(root):
        relpath = path.relative_to(root).as_posix()
        try:
            # bytes: ast honours a UTF-8 BOM and a coding line, exactly as the interpreter does
            yield relpath, ast.parse(path.read_bytes(), filename=relpath)
        except SyntaxError as exc:  # bad syntax, a null byte, an unknown coding, invalid UTF-8
            yield relpath, Violation("G1", relpath, 0, f"cannot be parsed ({type(exc).__name__})")


def scan_tree(root: Path) -> list[Violation]:
    """All G1, G2, G3 and G10 to G12 violations under `root` (a package directory)."""
    found: list[Violation] = []
    for relpath, parsed in _parsed(root):
        if isinstance(parsed, Violation):
            found.append(parsed)
        else:
            found.extend(_Module(relpath, parsed, root).run())
    return sorted(found, key=lambda v: (v.rule, v.path, v.line, v.message))


def violations_of(root: Path, rule: str) -> list[Violation]:
    return [v for v in scan_tree(root) if v.rule == rule]


def g1_import_violations(root: Path) -> list[Violation]:
    return violations_of(root, "G1")


def g2_network_violations(root: Path) -> list[Violation]:
    return violations_of(root, "G2")


def g3_literal_violations(root: Path) -> list[Violation]:
    return violations_of(root, "G3")


def g10_allowlist_violations(root: Path) -> list[Violation]:
    return violations_of(root, "G10")


def g11_seam_violations(root: Path) -> list[Violation]:
    return violations_of(root, "G11")


def g12_reexport_violations(root: Path) -> list[Violation]:
    return violations_of(root, "G12")


def collect_import_refs(root: Path) -> list[ImportRef]:
    """Every import the tree makes (the allowlist's input), parse failures excluded."""
    refs: list[ImportRef] = []
    for relpath, parsed in _parsed(root):
        if isinstance(parsed, ast.Module):
            refs.extend(_imports_of(root, relpath, parsed))
    return refs


def allowlist_problems(
    refs: list[ImportRef], table: dict[str, frozenset[str] | None] | None = None
) -> list[str]:
    """Imports missing from `table`, imports in a file the row does not allow, and STALE rows."""
    table = IMPORT_ALLOWLIST if table is None else table
    external = [r for r in refs if not in_package(r.module)]
    problems: list[str] = []
    for ref in external:
        if ref.module not in table:
            problems.append(f"{ref.path}:{ref.line} imports {ref.module}: not on the allowlist")
        elif table[ref.module] is not None and ref.path not in table[ref.module]:  # type: ignore[operator]
            problems.append(f"{ref.path}:{ref.line} imports {ref.module}: file not allowed")
    importers: dict[str, set[str]] = {}
    for ref in external:
        importers.setdefault(ref.module, set()).add(ref.path)
    for module, files in table.items():
        if module not in importers:
            problems.append(f"stale allowlist row {module}: no file imports it")
        elif files is not None:
            problems += [
                f"stale allowlist row {module}: {path} does not import it"
                for path in sorted(files - importers[module])
            ]
    return problems


def module_all(root: Path, relpath: str) -> list[str] | None:
    """The literal `__all__` of a module, or None when it has none."""
    tree = ast.parse((root / relpath).read_bytes())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            return [ast.literal_eval(e) for e in node.value.elts]  # type: ignore[attr-defined]
    return None


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


def _requirement_name(requirement: str) -> str:
    match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
    return _normalize(match.group(1)) if match else ""


def _declared_requirements(pyproject: dict[str, object]) -> Iterator[str]:
    project = pyproject.get("project", {})
    assert isinstance(project, dict)
    yield from project.get("dependencies", [])
    for group in project.get("optional-dependencies", {}).values():
        yield from group
    for group in pyproject.get("dependency-groups", {}).values():  # type: ignore[union-attr]
        yield from (entry for entry in group if isinstance(entry, str))
    uv = pyproject.get("tool", {}).get("uv", {})  # type: ignore[union-attr]
    yield from uv.get("dev-dependencies", [])


def g4_dependency_violations(pyproject_text: str, lock_text: str | None) -> list[str]:
    """Forbidden packages declared in pyproject.toml or resolved in uv.lock."""
    problems: list[str] = []
    try:
        declared = {
            _requirement_name(r) for r in _declared_requirements(tomllib.loads(pyproject_text))
        }
    except tomllib.TOMLDecodeError:
        return ["G4 pyproject.toml cannot be parsed"]
    problems += [
        f"G4 pyproject.toml declares {n}" for n in sorted(declared & FORBIDDEN_DEPENDENCIES)
    ]
    if lock_text is not None:
        try:
            packages = tomllib.loads(lock_text).get("package", [])
        except tomllib.TOMLDecodeError:
            return [*problems, "G4 uv.lock cannot be parsed"]
        locked = {_normalize(p.get("name", "")) for p in packages}
        problems += [f"G4 uv.lock resolves {n}" for n in sorted(locked & FORBIDDEN_DEPENDENCIES)]
    return problems
