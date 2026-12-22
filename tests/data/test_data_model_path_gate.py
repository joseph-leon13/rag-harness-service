"""G1 to G4, G10, G11: the service reaches models only through gateway/client.py (ADR 0002).

The gates live in tests/modelpathgate.py as functions over a root directory. A rule is proven here
by writing its violation into a STUB tree (every real src path, empty files) and asserting the gate
names it; the real tree must scan clean. Every table is pinned literally below and each row has its
own case, so deleting, widening or adding a row fails a test. A static scan cannot prove all egress
(see the docstring there): the allowlist bounds what the package may import, and the keys living
only in the Gateway are the physical guarantee.

Snippets that name provider variables are built from fragments at run time, so this file never
spells a provider variable next to an environment read.
"""

import ast
import textwrap
from pathlib import Path

import pytest

from tests import modelpathgate as gate
from tests.modelpathgate import (
    CLIENT,
    PROJECT_ROOT,
    SRC_ROOT,
    allowlist_problems,
    collect_import_refs,
    g1_import_violations,
    g2_network_violations,
    g3_literal_violations,
    g4_dependency_violations,
    g10_allowlist_violations,
    g11_seam_violations,
    g12_reexport_violations,
    module_all,
    scan_tree,
)

REAL_REFS = collect_import_refs(SRC_ROOT)
BOOTSTRAP, PREFLIGHT = "gateway/bootstrap.py", "gateway/preflight.py"
EVAL_DATASETS = "evals/datasets/cache.py"  # the one non-Gateway network client
TRACING, CONFIG = "core/tracing_guard.py", "core/config.py"
OTHER = "services/rag.py"  # a module with no allowance of any kind


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """A stub of the real package: every src path exists, empty. Mutations never touch src/."""
    root = tmp_path / "rag_harness_service"
    for path in SRC_ROOT.rglob("*.py"):
        if "__pycache__" not in path.parts:
            stub = root / path.relative_to(SRC_ROOT)
            stub.parent.mkdir(parents=True, exist_ok=True)
            stub.touch()
    return root


def inject(tree: Path, relpath: str, code: str) -> None:
    path = tree / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    path.write_text(existing + textwrap.dedent(code), encoding="utf-8")


def flagged(tree: Path, rule_fn: object, relpath: str) -> bool:
    found = rule_fn(tree)  # type: ignore[operator]
    return bool(found) and {v.path for v in found} == {relpath}


def clean(tree: Path, rule_fn: object) -> bool:
    return rule_fn(tree) == []  # type: ignore[operator]


# ---- the real tree and the pinned tables -----------------------------------------------------


def test_the_real_tree_passes_every_gate() -> None:
    assert [str(v) for v in scan_tree(SRC_ROOT)] == []
    assert allowlist_problems(REAL_REFS) == []


def test_the_real_dependency_set_passes_g4() -> None:
    assert (
        g4_dependency_violations(
            (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"),
            (PROJECT_ROOT / "uv.lock").read_text(encoding="utf-8"),
        )
        == []
    )


def test_a_stub_tree_is_clean(tree: Path) -> None:
    assert scan_tree(tree) == []


def sorted_pin(pin: dict[str, list[str]]) -> dict[str, list[str]]:
    return {k: sorted(v) for k, v in pin.items()}


def as_lists(table: dict[str, frozenset[str] | None]) -> dict[str, list[str] | None]:
    return {k: None if v is None else sorted(v) for k, v in table.items()}


G1_PIN = {
    "openai": [CLIENT],
    "langchain_openai": [CLIENT],
    "langsmith": [TRACING],
    "litellm": [],
    "boto3": [],
    "botocore": [],
    "anthropic": [],
    "langchain_anthropic": [],
    "langchain_aws": [],
    "google.genai": [],
    "google.generativeai": [],
    "cohere": [],
    "mistralai": [],
    "sentence_transformers": [],
    "torch": [],
    "transformers": [],
}
G2_PIN = {
    "httpx": [CLIENT, BOOTSTRAP, PREFLIGHT, EVAL_DATASETS],
    "httpx2": [],
    "requests": [],
    "urllib3": [],
    "aiohttp": [],
    "urllib.request": [],
    "http.client": [],
    "socket": [],
    "websockets": [],
    "ftplib": [],
    "smtplib": [],
    "asyncio.open_connection": [],
    "asyncio.open_unix_connection": [],
    "asyncio.start_server": [],
    "asyncio.start_unix_server": [],
    "asyncio.create_subprocess_exec": [],
    "asyncio.create_subprocess_shell": [],
}
MODEL_CLIENT_PIN = {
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
PROCESS_PIN = (
    "os.system",
    "os.popen",
    "os.exec",
    "os.spawn",
    "os.posix_spawn",
    "os.fork",
)
DYNAMIC_CALLS_PIN = {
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
DYNAMIC_BARE_PIN = {"eval", "exec", "compile", "__import__", "vars", "globals", "locals"}
DYNAMIC_NAMES_PIN = {"sys.modules", "sys.meta_path", "sys.path_hooks", "sys.path", "__builtins__"}
DYNAMIC_ATTRIBUTES_PIN = {
    "__dict__",
    "__globals__",
    "__builtins__",
    "__subclasses__",
    "__code__",
    "__loader__",
}
HOSTS_PIN = (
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
PREFIXES_PIN = ("OPENAI_", "ANTHROPIC_", "AWS_", "LANGCHAIN_", "LANGSMITH_")
DEPENDENCIES_PIN = {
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
RESTRICTED_ROWS_PIN = {
    "httpx": [CLIENT, BOOTSTRAP, PREFLIGHT, EVAL_DATASETS],
    "csv": ["pipelines/ingestion/table_chunker.py"],
    "gzip": ["evals/runs/storage.py"],
    "importlib.resources": ["domain_profile/loader.py", "migrations/versioning.py"],
    "langchain_openai": [CLIENT],
    "langsmith": [TRACING],
    "openai": [CLIENT],
    "opentelemetry.context": ["core/observability.py"],
    "opentelemetry.exporter.otlp.proto.http.metric_exporter": ["core/telemetry.py"],
    "opentelemetry.exporter.otlp.proto.http.trace_exporter": ["core/telemetry.py"],
    "opentelemetry.instrumentation.httpx": [CLIENT],
    "opentelemetry.instrumentation.psycopg": ["container.py"],
    "opentelemetry.metrics": ["core/telemetry.py"],
    "opentelemetry.sdk.metrics": ["core/telemetry.py"],
    "opentelemetry.sdk.metrics.export": ["core/telemetry.py"],
    "opentelemetry.sdk.metrics.view": ["core/telemetry.py"],
    "opentelemetry.sdk.resources": ["core/telemetry.py"],
    "opentelemetry.sdk.trace": ["core/telemetry.py"],
    "opentelemetry.sdk.trace.export": ["core/telemetry.py"],
    "opentelemetry.trace": ["core/observability.py", "core/telemetry.py"],
    "os": [BOOTSTRAP, CONFIG, TRACING],
    "platform": ["evals/environment.py"],
    "snowballstemmer": ["retrieval/lexical/analyzer.py"],
    "sqlite3": ["evals/embedding_cache.py"],
    "sys": [BOOTSTRAP, "migrations/cli.py"],
    "zipfile": [EVAL_DATASETS],
    "zlib": [EVAL_DATASETS],
}


def test_every_deny_table_is_pinned_literally() -> None:
    assert as_lists(gate.G1_IMPORTS) == sorted_pin(G1_PIN)
    assert as_lists(gate.G2_IMPORTS) == sorted_pin(G2_PIN)
    assert set(gate.MODEL_CLIENT_NAMES) == MODEL_CLIENT_PIN
    assert gate.PROCESS_NAMES == PROCESS_PIN
    assert gate.MODEL_CLIENT_ALLOWED == {CLIENT}
    assert set(gate.HTTP_CLIENT_NAMES) == {
        "httpx.AsyncClient",
        "httpx.Client",
        "httpx2.AsyncClient",
        "httpx2.Client",
    }
    assert set(gate.DYNAMIC_CALLS) == DYNAMIC_CALLS_PIN
    assert set(gate.DYNAMIC_BARE_NAMES) == DYNAMIC_BARE_PIN
    assert {k: sorted(v) for k, v in gate.DYNAMIC_BARE_ALLOWED.items()} == {
        "vars": ["core/text.py"]
    }
    assert set(gate.DYNAMIC_NAMES) == DYNAMIC_NAMES_PIN
    assert set(gate.DYNAMIC_ATTRIBUTES) == DYNAMIC_ATTRIBUTES_PIN
    assert gate.PROVIDER_HOSTS == HOSTS_PIN
    assert gate.PROVIDER_ENV_PREFIXES == PREFIXES_PIN
    assert set(gate.ENV_ALLOWED) == {CONFIG, TRACING}
    assert set(gate.FORBIDDEN_DEPENDENCIES) == DEPENDENCIES_PIN
    assert gate.CLIENT_MODULE == "rag_harness_service.gateway.client"
    assert set(gate.CLIENT_IMPORTERS) == {"container.py", "evals/environment.py"}
    assert set(gate.CLIENT_PUBLIC_NAMES) == {"GatewayModelProvider"}


def test_the_allowlist_has_no_free_rows_for_anything_that_can_reach_the_network() -> None:
    restricted = {k: sorted(v) for k, v in gate.IMPORT_ALLOWLIST.items() if v is not None}
    assert restricted == sorted_pin(RESTRICTED_ROWS_PIN)
    for banned in ("socket", "ssl", "subprocess", "http.server", "anyio", "httpcore", "importlib"):
        assert banned not in gate.IMPORT_ALLOWLIST


def test_every_allowed_file_exists_so_a_rename_cannot_leave_a_stale_allowance() -> None:
    files = {f for fs in RESTRICTED_ROWS_PIN.values() for f in fs} | {
        "container.py",
        "core/text.py",
    }
    assert sorted(f for f in files if not (SRC_ROOT / f).is_file()) == []
    assert all(f.endswith(".py") and "*" not in f for f in files)


# ---- G1 / G2: one case per deny row, both directions -----------------------------------------


def import_snippet(root: str) -> str:
    if root.startswith("asyncio."):
        return f"from asyncio import {root.split('.')[1]}\n"
    return f"import {root}\n"


@pytest.mark.parametrize("root", sorted(G1_PIN))
def test_g1_row_blocks_everyone_but_its_allowed_files(tree: Path, root: str) -> None:
    for allowed in G1_PIN[root]:
        inject(tree, allowed, import_snippet(root))
    assert clean(tree, g1_import_violations)
    inject(tree, OTHER, import_snippet(root))
    assert flagged(tree, g1_import_violations, OTHER)


@pytest.mark.parametrize("root", sorted(G2_PIN))
def test_g2_row_blocks_everyone_but_its_allowed_files(tree: Path, root: str) -> None:
    for allowed in G2_PIN[root]:
        inject(tree, allowed, import_snippet(root))
    assert clean(tree, g2_network_violations)
    inject(tree, OTHER, import_snippet(root))
    assert flagged(tree, g2_network_violations, OTHER)


@pytest.mark.parametrize("name", sorted(MODEL_CLIENT_PIN))
def test_each_model_client_name_is_refused_outside_the_seam(tree: Path, name: str) -> None:
    inject(tree, CLIENT, f"from some_sdk import {name}\nx = {name}()\n")
    assert clean(tree, g1_import_violations)
    inject(tree, "services/eval.py", f"from some_sdk import {name} as Alias\n")
    assert flagged(tree, g1_import_violations, "services/eval.py")
    inject(tree, OTHER, f"x = {name}()\n")  # a bare, never-imported name
    assert OTHER in {v.path for v in g1_import_violations(tree)}


@pytest.mark.parametrize(
    "dotted", ["httpx.AsyncClient", "httpx.Client", "httpx2.AsyncClient", "httpx2.Client"]
)
def test_each_http_client_class_is_refused_by_name_outside_the_gateway_modules(
    tree: Path, dotted: str
) -> None:
    module, cls = dotted.split(".")
    inject(tree, OTHER, f"import {module} as h\nc = h.{cls}()\n")
    assert any("the HTTP client" in v.message for v in g2_network_violations(tree))


PROCESS_CALLS = {
    "os.system": "os.system('x')",
    "os.popen": "os.popen('x')",
    "os.exec": "os.execv('a', [])",
    "os.spawn": "os.spawnl(0, 'a')",
    "os.posix_spawn": "os.posix_spawn('a', [], {})",
    "os.fork": "os.fork()",
}


@pytest.mark.parametrize("prefix", PROCESS_PIN)
def test_each_process_spawning_function_is_refused(tree: Path, prefix: str) -> None:
    inject(tree, CONFIG, f"import os\n{PROCESS_CALLS[prefix]}\n")  # config may import os, not spawn
    assert flagged(tree, g2_network_violations, CONFIG)


DYNAMIC_CALL_CODE = {
    "__import__": "__import__('x')",
    "exec": "exec('x')",
    "eval": "eval('x')",
    "compile": "compile('x', 'f', 'exec')",
    "builtins.__import__": "import builtins\nbuiltins.__import__('x')",
    "builtins.exec": "import builtins\nbuiltins.exec('x')",
    "builtins.eval": "import builtins\nbuiltins.eval('x')",
    "builtins.compile": "import builtins\nbuiltins.compile('x', 'f', 'exec')",
    "importlib.import_module": "import importlib\nimportlib.import_module(n)",
    "importlib.__import__": "import importlib\nimportlib.__import__(n)",
    "importlib.util.module_from_spec": "import importlib.util\nimportlib.util.module_from_spec(s)",
    "importlib.util.spec_from_file_location": (
        "import importlib.util\nimportlib.util.spec_from_file_location('a', 'b')"
    ),
    "runpy.run_module": "import runpy\nrunpy.run_module('x')",
    "runpy.run_path": "import runpy\nrunpy.run_path('x')",
    "pkgutil.resolve_name": "import pkgutil\npkgutil.resolve_name('x')",
    "operator.attrgetter": "import operator\noperator.attrgetter('x')",
}


@pytest.mark.parametrize("call", sorted(DYNAMIC_CALLS_PIN))
def test_each_dynamic_call_is_refused_by_name(tree: Path, call: str) -> None:
    inject(tree, OTHER, DYNAMIC_CALL_CODE[call] + "\n")
    assert any("calls" in v.message for v in g1_import_violations(tree)), call


@pytest.mark.parametrize("name", sorted(DYNAMIC_BARE_PIN))
def test_a_bare_reference_to_a_dynamic_builtin_is_refused_not_only_a_call(
    tree: Path, name: str
) -> None:
    inject(tree, OTHER, f"handler = {name}\n")
    assert flagged(tree, g1_import_violations, OTHER)
    inject(tree, "services/eval.py", f"items = map({name}, [])\n")
    assert "services/eval.py" in {v.path for v in g1_import_violations(tree)}


def test_vars_is_allowed_in_the_one_reviewed_module_only(tree: Path) -> None:
    inject(tree, "core/text.py", "def f(cls):\n    return vars(cls)\n")
    assert clean(tree, g1_import_violations)
    inject(tree, OTHER, "def f(cls):\n    return vars(cls)\n")
    assert flagged(tree, g1_import_violations, OTHER)


@pytest.mark.parametrize("name", sorted(DYNAMIC_NAMES_PIN - {"__builtins__"}))
def test_each_interpreter_state_name_is_refused(tree: Path, name: str) -> None:
    module, attribute = name.split(".")
    inject(tree, OTHER, f"import {module}\nx = {module}.{attribute}\n")
    assert any("cannot follow" in v.message for v in g1_import_violations(tree))


def test_the_builtins_dict_name_is_refused(tree: Path) -> None:
    inject(tree, OTHER, "x = __builtins__\n")
    assert flagged(tree, g1_import_violations, OTHER)


@pytest.mark.parametrize("attribute", sorted(DYNAMIC_ATTRIBUTES_PIN))
def test_each_internals_attribute_is_refused_on_anything(tree: Path, attribute: str) -> None:
    inject(tree, OTHER, f"def f(o):\n    return o.{attribute}\n")
    assert flagged(tree, g1_import_violations, OTHER)


@pytest.mark.parametrize("name", ["eval", "exec", "compile"])
def test_core_text_may_use_vars_only_not_the_other_dynamic_builtins(tree: Path, name: str) -> None:
    inject(tree, "core/text.py", f"x = {name}('1')\n")
    assert flagged(tree, g1_import_violations, "core/text.py")


def test_a_dotted_import_alias_reaching_a_network_submodule_is_refused(tree: Path) -> None:
    inject(tree, OTHER, "import urllib.parse\nurllib.request.urlopen('http://x')\n")
    assert flagged(tree, g2_network_violations, OTHER)


def test_from_os_import_path_follows_the_os_row_not_a_missing_os_path_row(tree: Path) -> None:
    assert gate.MEMBER_NOT_MODULE == {"os.path"}
    inject(tree, CONFIG, "from os import path\n")
    assert clean(tree, g10_allowlist_violations)
    inject(tree, OTHER, "from os import path\n")
    assert flagged(tree, g10_allowlist_violations, OTHER)


def test_star_imports_are_refused(tree: Path) -> None:
    inject(tree, OTHER, "from typing import *\n")
    assert flagged(tree, g1_import_violations, OTHER)


# ---- G3: hosts, variable names, environment --------------------------------------------------


@pytest.mark.parametrize("host", HOSTS_PIN)
def test_each_provider_host_is_refused_in_a_literal(tree: Path, host: str) -> None:
    inject(tree, OTHER, f'URL = "https://{host}/v1"\n')
    assert flagged(tree, g3_literal_violations, OTHER)


def test_hosts_are_matched_case_insensitively_and_across_concatenation_and_bytes(
    tree: Path,
) -> None:
    for number, code in enumerate(
        [
            'URL = "HTTPS://API.OPENAI.COM"\n',
            'URL = "https://api." + "openai.com"\n',
            'URL = b"https://api.groq.com"\n',
            'URL = f"https://api.openai.com/{x}"\n',
            'URL = "a" + "b" + "https://api.openai." + "com"\n',
        ]
    ):
        inject(tree, f"services/h{number}.py", code)
    assert {v.path for v in g3_literal_violations(tree)} == {f"services/h{n}.py" for n in range(5)}


def env_snippet(style: str, name: str) -> str:
    return {
        "subscript": f'import os\nk = os.environ["{name}"]\n',
        "get": f'import os\nk = os.environ.get("{name}")\n',
        "setdefault": f'import os\nk = os.environ.setdefault("{name}", "x")\n',
        "pop": f'import os\nk = os.environ.pop("{name}")\n',
        "getenv": f'import os\nk = os.getenv("{name}")\n',
        "getenvb": f'import os\nk = os.getenvb(b"{name}")\n',
        "environb": f'import os\nk = os.environb[b"{name}"]\n',
        "environb-get": f'import os\nk = os.environb.get(b"{name}")\n',
        "compare": f'import os\nok = "{name}" in os.environ\n',
        "alias": f'import os as o\nk = o.environ["{name}"]\n',
        "from-environ": f'from os import environ as e\nk = e.get("{name}")\n',
        "from-getenv": f'from os import getenv\nk = getenv("{name}")\n',
        "getattr": f'import os\nk = getattr(os, "environ")["{name}"]\n',
        "rebinding": f'import os\nenv = os.environ\nk = env["{name}"]\n',
    }[style]


ENV_STYLES = [
    "subscript",
    "get",
    "setdefault",
    "pop",
    "getenv",
    "getenvb",
    "environb",
    "environb-get",
    "compare",
    "alias",
    "from-environ",
    "from-getenv",
    "getattr",
    "rebinding",
]


@pytest.mark.parametrize("style", ENV_STYLES)
@pytest.mark.parametrize("prefix", PREFIXES_PIN)
def test_a_provider_variable_read_is_refused_in_every_style_and_prefix(
    tree: Path, prefix: str, style: str
) -> None:
    for number, name in enumerate((prefix + "ZZ", (prefix + "ZZ").lower(), prefix.title() + "Zz")):
        inject(tree, f"services/e{number}.py", env_snippet(style, name))
    flagged_paths = {v.path for v in g3_literal_violations(tree)}
    assert flagged_paths == {f"services/e{n}.py" for n in range(3)}
    reads = [v for v in g3_literal_violations(tree) if "reads the provider variable" in v.message]
    assert {v.path for v in reads} == {f"services/e{n}.py" for n in range(3)}


@pytest.mark.parametrize(
    "code",
    [
        "import os\nk = os.environ.get(name)\n",
        "import os as o\nk = o.environ.get(name)\n",
        "import os\nk = os.getenv(name)\n",
        "import os\nsnapshot = dict(os.environ)\n",
        "import os\nitems = os.environ.items()\n",
        "import os\ncopy = os.environ.copy()\n",
    ],
)
def test_an_environment_read_without_a_literal_name_is_refused(tree: Path, code: str) -> None:
    inject(tree, OTHER, code)
    assert flagged(tree, g3_literal_violations, OTHER)


def test_plain_environment_names_are_fine_and_the_allowed_modules_may_read_anything(
    tree: Path,
) -> None:
    inject(tree, BOOTSTRAP, 'import os\nv = os.environ.get("RAG_SECRETS_DIR")\n')
    inject(tree, CONFIG, "import os\nitems = os.environ.items()\n")
    inject(tree, TRACING, "import os\nos.environ[f'{p}X'] = 'false'\n")
    assert clean(tree, g3_literal_violations)


@pytest.mark.parametrize("prefix", PREFIXES_PIN)
def test_a_provider_named_literal_field_or_env_prefix_is_refused_in_any_case(
    tree: Path, prefix: str
) -> None:
    for number, code in enumerate(
        [
            f'NAMES = ["{prefix}ZZ"]\n',
            f'NAMES = ["{prefix.lower()}zz"]\n',
            f'class S:\n    env_prefix = "{prefix.lower()}"\n',
            f'class S:\n    config = dict(env_prefix="{prefix}")\n',
            f'class S:\n    config = dict(env_prefix="{prefix.rstrip("_")}")\n',
            f"class S:\n    {prefix.lower()}zz: str = ''\n",
            f"{prefix}ZZ = 1\n",
        ]
    ):
        inject(tree, f"services/n{number}.py", code)
    assert {v.path for v in g3_literal_violations(tree)} == {f"services/n{n}.py" for n in range(7)}


def test_the_settings_module_may_declare_provider_named_fields_and_read_the_environment(
    tree: Path,
) -> None:
    inject(tree, CONFIG, f"class S:\n    {PREFIXES_PIN[0].lower()}zz: str = ''\n")
    inject(tree, TRACING, f"{PREFIXES_PIN[1]}ZZ = 1\nNAME = '{PREFIXES_PIN[0]}ZZ'\n")
    assert clean(tree, g3_literal_violations)


def test_the_seam_itself_may_not_name_a_provider_variable(tree: Path) -> None:
    inject(tree, CLIENT, f'NAME = "{PREFIXES_PIN[0]}ZZ"\n')
    assert flagged(tree, g3_literal_violations, CLIENT)


@pytest.mark.parametrize(
    "code",
    [
        '"""Mentions api.openai.com and OPENAI_ZZ in a docstring."""\n',
        "# api.openai.com OPENAI_ZZ in a comment\nx = 1\n",
        'NAME = "not_openai_zz"\n',
        'NAME = "openai_zz has spaces"\n',
        'NAME = "openai_zz-dash"\n',
        'NAME = "myopenai_zz"\n',
        "my_openai_zz = 1\n",
        "def f(socket):\n    s = socket\n    return s.x\n",
        'import json\ncls = getattr(json, "dumps")\n',
        "def f(o):\n    return getattr(o, 'name', None)\n",
        "def f(o, n):\n    return getattr(o, n)\n",
        "def f(p):\n    return p.compile()\n",
        "from re import compile\nP = compile('a')\n",
        "import re\nP = re.compile('a')\n",
        "from urllib.parse import urlsplit\nurlsplit('http://x')\n",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import pathlib\n",
    ],
)
def test_ordinary_code_is_not_flagged(tree: Path, code: str) -> None:
    inject(tree, OTHER, code)
    assert [str(v) for v in scan_tree(tree)] == []


# ---- the evasions an alias-aware scan must follow --------------------------------------------

EVASIONS = {
    "import-alias": "import openai as o\n",
    "from-alias": "from openai import AsyncOpenAI as X\n",
    "function-level": "def f():\n    import boto3\n",
    "type-checking": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import anthropic\n",
    "try-import": "try:\n    import litellm\nexcept ImportError:\n    pass\n",
    "dotted-submodule": "import botocore.session\n",
    "from-namespace": "from google import genai\n",
    "from-urllib": "from urllib import request\n",
    "bare-urllib-attribute": "import urllib\nurllib.request.urlopen('http://x')\n",
    "urllib-from-function": "from urllib.request import urlopen\n",
    "dunder-import-concat": "m = __import__('open' + 'ai')\n",
    "importlib-alias": "import importlib as il\nm = il.import_module(name)\n",
    "importlib-from": "from importlib import import_module as load\nm = load(name)\n",
    "rebinding": "import importlib\nloader = importlib\nloader.import_module(x)\n",
    "rebinding-two-hops": "import importlib\nb = a\na = importlib\nb.import_module(x)\n",
    "getattr-computed": "import json\ndef f(name):\n    return getattr(json, name)\n",
    "getattr-nested-computed": (
        "import json\ndef f(name):\n    return getattr(getattr(json, 'x'), name)\n"
    ),
    "setattr-module": "import json\nsetattr(json, 'dumps', print)\n",
    "unparseable": "def broken(:\n",
    "null-byte": "x = 1\x00\n",
}


@pytest.mark.parametrize("case", sorted(EVASIONS))
def test_every_evasion_is_caught_by_the_whole_scan(tree: Path, case: str) -> None:
    inject(tree, OTHER, EVASIONS[case])
    found = scan_tree(tree)
    assert found, case
    assert {v.path for v in found} == {OTHER}


@pytest.mark.parametrize(
    "code",
    [
        "import importlib\nb = a\na = importlib\nb.import_module(x)\n",
        "import importlib\nloader = importlib\nloader.import_module(x)\n",
    ],
)
def test_a_rebinding_chain_is_followed_to_the_dynamic_call(tree: Path, code: str) -> None:
    inject(tree, OTHER, code)
    assert any("calls importlib.import_module" in v.message for v in g1_import_violations(tree))


def test_one_forbidden_module_is_reported_once_not_per_use(tree: Path) -> None:
    inject(tree, OTHER, "import socket\nsocket.create_connection(a)\nsocket.gethostname()\n")
    assert len(g2_network_violations(tree)) == 1


def test_the_rebinding_chain_through_a_non_import_is_not_an_alias(tree: Path) -> None:
    inject(tree, OTHER, "def f(request):\n    e = request.environ\n    return e['PATH']\n")
    assert scan_tree(tree) == []


@pytest.mark.parametrize(
    "payload",
    [b"x = 1\n\xff\xfe\n", b"# coding: nonexistent-codec\nx = 1\n", b"def broken(:\n"],
)
def test_an_unreadable_file_is_a_violation_not_a_skip(tree: Path, payload: bytes) -> None:
    (tree / OTHER).write_bytes(payload)
    assert [v.message for v in g1_import_violations(tree)] and flagged(
        tree, g1_import_violations, OTHER
    )


def test_a_utf8_bom_file_parses_like_the_interpreter_does(tree: Path) -> None:
    (tree / OTHER).write_bytes(b"\xef\xbb\xbfimport re\nP = re.compile('a')\n")
    assert scan_tree(tree) == []
    (tree / OTHER).write_bytes(b"\xef\xbb\xbfimport openai\n")
    assert flagged(tree, g1_import_violations, OTHER)


def test_pycache_is_not_scanned_and_a_new_package_is(tree: Path) -> None:
    cache = tree / "services" / "__pycache__"
    cache.mkdir()
    (cache / "bad.py").write_text("import openai\n", encoding="utf-8")
    assert scan_tree(tree) == []
    inject(tree, "newpkg/deep/fresh.py", "import openai\nimport socket\n")
    assert {v.rule for v in scan_tree(tree)} >= {"G1", "G2", "G10"}


def test_a_provider_variable_read_is_reported_as_a_read(tree: Path) -> None:
    inject(tree, OTHER, env_snippet("subscript", PREFIXES_PIN[0] + "ZZ"))
    assert any("reads the provider variable" in str(v) for v in g3_literal_violations(tree))


# ---- G10: the import allowlist ---------------------------------------------------------------

DENIED_MODULES = [
    "subprocess",
    "ssl",
    "socket",
    "http.server",
    "http.client",
    "anyio",
    "httpcore",
    "h11",
    "xmlrpc.client",
    "xmlrpc.server",
    "socketserver",
    "ctypes",
    "importlib",
    "importlib.util",
    "importlib.metadata",
    "pkgutil",
    "operator",
    "builtins",
    "runpy",
    "pickle",
    "marshal",
    "multiprocessing",
    "threading",
    "shutil",
    "tempfile",
    "webbrowser",
    "imaplib",
    "urllib.request",
    "urllib.robotparser",
    "requests",
    "aiohttp",
    "grpc",
    "tiktoken",
    "uvicorn",
    "totally_unreviewed_package",
]


@pytest.mark.parametrize("module", DENIED_MODULES)
def test_an_import_that_is_not_a_reviewed_row_fails_g10(tree: Path, module: str) -> None:
    inject(tree, OTHER, f"import {module}\n")
    assert flagged(tree, g10_allowlist_violations, OTHER)
    found = g10_allowlist_violations(tree)
    assert "review it and add a row" in found[0].message
    inject(tree, "services/eval.py", f"from {module} import something\n")
    assert "services/eval.py" in {v.path for v in g10_allowlist_violations(tree)}


@pytest.mark.parametrize(
    "code",
    [
        "from asyncio import open_connection\n",
        "import asyncio\nasyncio.open_connection('h', 1)\n",
        "import asyncio\nasyncio.start_server(f, 'h', 1)\n",
    ],
)
def test_asyncio_stream_functions_are_named_even_though_asyncio_is_a_row(
    tree: Path, code: str
) -> None:
    inject(tree, OTHER, code)
    assert flagged(tree, g2_network_violations, OTHER)
    assert clean(tree, g10_allowlist_violations)


@pytest.mark.parametrize(
    "code",
    [
        "import subprocess\n",
        "def f():\n    import ssl\n",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import http.server\n",
        "try:\n    import anyio\nexcept ImportError:\n    pass\n",
        "from xmlrpc import client\n",
        "from socket import create_connection\n",
        "import os, socket\n",
    ],
)
def test_the_allowlist_sees_function_level_conditional_and_from_forms(
    tree: Path, code: str
) -> None:
    inject(tree, OTHER, code)
    assert OTHER in {v.path for v in g10_allowlist_violations(tree)}


@pytest.mark.parametrize("module", sorted(gate.IMPORT_ALLOWLIST))
def test_removing_any_allowlist_row_makes_the_real_tree_fail(module: str) -> None:
    table = {k: v for k, v in gate.IMPORT_ALLOWLIST.items() if k != module}
    problems = allowlist_problems(REAL_REFS, table)
    assert problems and all(module in p for p in problems)


@pytest.mark.parametrize("module", sorted(RESTRICTED_ROWS_PIN))
def test_a_restricted_row_names_exactly_the_files_that_import_it(module: str) -> None:
    for dropped in RESTRICTED_ROWS_PIN[module]:
        files = frozenset(set(RESTRICTED_ROWS_PIN[module]) - {dropped})
        table = {**gate.IMPORT_ALLOWLIST, module: files}
        assert any(dropped in p for p in allowlist_problems(REAL_REFS, table))
    widened = frozenset({*RESTRICTED_ROWS_PIN[module], "services/rag.py"})
    table = {**gate.IMPORT_ALLOWLIST, module: widened}
    assert any("stale allowlist row" in p for p in allowlist_problems(REAL_REFS, table))


def test_a_row_nothing_imports_is_stale_and_so_is_one_for_a_removed_import() -> None:
    table = {**gate.IMPORT_ALLOWLIST, "never_imported_module": None}
    assert any("never_imported_module" in p for p in allowlist_problems(REAL_REFS, table))
    without = [r for r in REAL_REFS if r.module != "random"]
    assert any("stale allowlist row random" in p for p in allowlist_problems(without))


@pytest.mark.parametrize("module", sorted(RESTRICTED_ROWS_PIN))
def test_a_restricted_module_is_refused_in_any_other_file(tree: Path, module: str) -> None:
    for allowed in RESTRICTED_ROWS_PIN[module]:
        inject(tree, allowed, f"import {module}\n")
    assert clean(tree, g10_allowlist_violations)
    inject(tree, OTHER, f"import {module}\n")
    assert flagged(tree, g10_allowlist_violations, OTHER)
    assert "allowed only in" in g10_allowlist_violations(tree)[0].message


# ---- G11: the seam ---------------------------------------------------------------------------

SEAM = "rag_harness_service.gateway.client"
SEAM_CASES = {
    "class-from-a-service": (OTHER, f"from {SEAM} import GatewayModelProvider\n"),
    "module-from-a-service": (OTHER, f"import {SEAM}\n"),
    "module-alias": (OTHER, f"import {SEAM} as c\nx = c.httpx\n"),
    "module-from-package": (OTHER, "from rag_harness_service.gateway import client\n"),
    "module-from-package-attribute": (
        "container.py",
        "from rag_harness_service.gateway import client\nx = client.openai\n",
    ),
    "private-name-in-container": ("container.py", f"from {SEAM} import _strip_ambient_headers\n"),
    "constant-in-container": ("container.py", f"from {SEAM} import _CHAT_CACHE_SIZE\n"),
    "relative-class": ("gateway/errors.py", "from .client import GatewayModelProvider\n"),
    "relative-module": ("gateway/errors.py", "from . import client\n"),
    "relative-httpx": ("gateway/errors.py", "from .client import httpx\n"),
    "relative-parent": ("harness/agents.py", "from ..gateway.client import GatewayModelProvider\n"),
    "relative-model-client": ("gateway/errors.py", "from .client import ChatOpenAI\n"),
    "sdk-http-client": (OTHER, f"from {SEAM} import DefaultAsyncHttpxClient\n"),
    "reach-without-importing-the-seam": (
        "container.py",
        "from rag_harness_service import gateway\nx = gateway.client._strip_ambient_headers\n",
    ),
}
# the rule each case must be reported under (a case caught by some other rule is not proof)
SEAM_RULES = {
    "class-from-a-service": "G11",
    "module-from-a-service": "G11",
    "module-alias": "G11",
    "module-from-package": "G11",
    "module-from-package-attribute": "G11",
    "private-name-in-container": "G11",
    "constant-in-container": "G11",
    "relative-class": "G11",
    "relative-module": "G11",
    "relative-httpx": "G11",
    "relative-parent": "G11",
    "relative-model-client": "G1",
    "sdk-http-client": "G1",
    "reach-without-importing-the-seam": "G11",
}


@pytest.mark.parametrize("case", sorted(SEAM_CASES))
def test_nothing_reaches_the_seam_or_through_it_except_the_class_from_the_container(
    tree: Path, case: str
) -> None:
    relpath, code = SEAM_CASES[case]
    inject(tree, relpath, code)
    assert {v.path for v in scan_tree(tree) if v.rule == SEAM_RULES[case]} == {relpath}, case


# ---- G12: reading a name from a module that only imports it -------------------------------

BIND = {  # real modules that bind the name by import (the importer rows themselves are allowed)
    "config-os": {CONFIG: "import os\n"},
    "bootstrap-sys": {BOOTSTRAP: "import sys\nimport yaml\n"},
    "tracing-os": {TRACING: "import os\n"},
    "ingestion-asyncio": {"services/ingestion.py": "import asyncio\n"},
    "preflight-httpx": {PREFLIGHT: "import httpx\n"},
    "client": {CLIENT: "import httpx\nimport openai\nclass GatewayModelProvider: ...\n"},
    "container": {"container.py": f"from {SEAM} import GatewayModelProvider\n"},
}
G12_CASES = {
    "from-config-os": ("config-os", "from rag_harness_service.core.config import os\n"),
    "from-config-os-alias": (
        "config-os",
        "from rag_harness_service.core.config import os as o\no.system('x')\n",
    ),
    "from-bootstrap-os": (
        "bootstrap-sys",
        "from rag_harness_service.gateway.bootstrap import sys\n",
    ),
    "from-bootstrap-yaml": (
        "bootstrap-sys",
        "from rag_harness_service.gateway.bootstrap import yaml\nyaml.load\n",
    ),
    "from-tracing-os": (
        "tracing-os",
        "from rag_harness_service.core.tracing_guard import os\nos.system('x')\n",
    ),
    "from-ingestion-asyncio": (
        "ingestion-asyncio",
        "from rag_harness_service.services.ingestion import asyncio\n"
        "asyncio.get_running_loop().create_connection\n",
    ),
    "from-preflight-httpx": (
        "preflight-httpx",
        "from rag_harness_service.gateway.preflight import httpx\n",
    ),
    "from-client-httpx": ("client", "from rag_harness_service.gateway.client import httpx\n"),
    "from-client-openai": ("client", "from rag_harness_service.gateway.client import openai\n"),
    "from-container-class": (
        "container",
        "from rag_harness_service.container import GatewayModelProvider\n",
    ),
    "attr-config-os": (
        "config-os",
        "from rag_harness_service.core import config\nconfig.os.system('x')\n",
    ),
    "attr-bootstrap-sys": (
        "bootstrap-sys",
        "import rag_harness_service.gateway.bootstrap as b\nb.sys.modules\n",
    ),
    "attr-bootstrap-httpx": (
        "bootstrap-sys",
        "import rag_harness_service.gateway.bootstrap as b\nb.yaml.load\n",
    ),
    "attr-preflight-httpx": (
        "preflight-httpx",
        "from rag_harness_service.gateway import preflight\npreflight.httpx.get('http://e')\n",
    ),
    "attr-container-class": (
        "container",
        "import rag_harness_service.container as c\nx = c.GatewayModelProvider\n",
    ),
    "attr-full-dotted": (
        "container",
        "import rag_harness_service.container\n"
        "x = rag_harness_service.container.GatewayModelProvider\n",
    ),
    "relative-from": ("config-os", "from ..core.config import os\n"),
    "relative-module-attr": ("config-os", "from ..core import config\nconfig.os\n"),
    "relative-same-package": ("preflight-httpx", "from .preflight import httpx\n"),
}


def _g12_target(case: str) -> str:
    return "gateway/errors.py" if case.startswith("relative-same") else OTHER


@pytest.mark.parametrize("case", sorted(G12_CASES))
def test_g12_a_name_read_from_a_module_that_only_imports_it_is_refused(
    tree: Path, case: str
) -> None:
    binding, code = G12_CASES[case]
    for relpath, text in BIND[binding].items():
        inject(tree, relpath, text)
    assert clean(tree, g12_reexport_violations), "the binding modules alone are clean"
    inject(tree, _g12_target(case), code)
    assert flagged(tree, g12_reexport_violations, _g12_target(case)), case


@pytest.mark.parametrize(
    "definition",
    [
        "def X(): ...\n",
        "async def X(): ...\n",
        "class X: ...\n",
        "X = 1\n",
        "X: int = 1\n",
        "X += 1\n",
        "X, Y = 1, 2\n",
        "[X, Y] = 1, 2\n",
        "if True:\n    X = 1\n",
        "if a:\n    pass\nelse:\n    X = 1\n",
        "try:\n    X = 1\nexcept ImportError:\n    pass\n",
        "try:\n    pass\nexcept ImportError:\n    X = 2\n",
        "try:\n    pass\nfinally:\n    X = 3\n",
        "try:\n    pass\nexcept ImportError:\n    pass\nelse:\n    X = 4\n",
        "with a:\n    X = 1\n",
        "for i in a:\n    X = i\n",
    ],
)
def test_g12_the_defining_module_may_be_read_from(tree: Path, definition: str) -> None:
    # the module ALSO imports the name first: whichever way it is defined, the definition wins
    inject(tree, "core/flags.py", "from typing import Any as X\n" + definition)
    inject(tree, OTHER, "from rag_harness_service.core.flags import X\n")
    inject(tree, "services/eval.py", "import rag_harness_service.core.flags as f\nf.X\n")
    assert clean(tree, g12_reexport_violations)


@pytest.mark.parametrize(
    "binding",
    [
        "import os as X\n",
        "from typing import Any as X\n",
        "from typing import X\n",
        "import X.sub\n",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from typing import X\n",
        "try:\n    import X\nexcept ImportError:\n    pass\nelse:\n    from y import X\n",
    ],
)
def test_g12_a_name_the_module_only_imports_is_refused_in_every_import_form(
    tree: Path, binding: str
) -> None:
    inject(tree, "core/flags.py", binding)
    inject(tree, OTHER, "from rag_harness_service.core.flags import X\n")
    assert flagged(tree, g12_reexport_violations, OTHER)


def test_g12_a_package_init_that_only_imports_a_name_is_refused(tree: Path) -> None:
    inject(tree, "gateway/__init__.py", "import os\n")
    inject(tree, OTHER, "from rag_harness_service.gateway import os\n")
    assert flagged(tree, g12_reexport_violations, OTHER)


def test_g12_a_missing_internal_module_is_not_a_crash_or_a_finding(tree: Path) -> None:
    inject(
        tree, OTHER, "from rag_harness_service.nowhere import X\nimport rag_harness_service.a.b\n"
    )
    assert clean(tree, g12_reexport_violations)


def test_g12_external_modules_are_never_looked_up_in_the_tree(tree: Path) -> None:
    # a file named like an external package's submodule, and the package __init__, must not matter
    inject(tree, "decoder.py", "import os\n")
    inject(tree, "__init__.py", "import decimal\n")
    inject(tree, OTHER, "import json\njson.decoder.os\nfrom collections import decimal\n")
    assert clean(tree, g12_reexport_violations)


def test_g12_an_edited_module_is_read_again_not_served_from_the_cache(tree: Path) -> None:
    inject(tree, "core/flags.py", "import os\n")
    inject(tree, OTHER, "from rag_harness_service.core.flags import os\n")
    assert flagged(tree, g12_reexport_violations, OTHER)
    (tree / "core/flags.py").write_text("os = 1  # defined now, and longer than before\n")
    assert clean(tree, g12_reexport_violations)


def test_seam_a_name_use_is_not_reported_again_after_its_import(tree: Path) -> None:
    inject(tree, OTHER, f"from {SEAM} import GatewayModelProvider\nx = GatewayModelProvider\n")
    assert len(g11_seam_violations(tree)) == 1


def test_g12_a_function_level_import_is_not_a_module_attribute(tree: Path) -> None:
    inject(tree, "core/flags.py", "def f():\n    import os\n")
    inject(tree, OTHER, "from rag_harness_service.core.flags import os\n")
    assert clean(tree, g12_reexport_violations)


def test_g12_a_submodule_and_an_unknown_name_are_not_a_reexport(tree: Path) -> None:
    inject(tree, OTHER, "from rag_harness_service.core import config\nconfig.nothing_here\n")
    inject(tree, "services/eval.py", "from rag_harness_service.core.flags import absent\n")
    assert clean(tree, g12_reexport_violations)


def test_g12_the_real_tree_has_no_reexports_to_hide_behind() -> None:
    assert g12_reexport_violations(SRC_ROOT) == []


def test_the_container_may_import_and_use_the_class(tree: Path) -> None:
    inject(
        tree,
        "container.py",
        f"from {SEAM} import GatewayModelProvider\nprovider = GatewayModelProvider()\n"
        "x = GatewayModelProvider.something\n",
    )
    assert clean(tree, g11_seam_violations)


@pytest.mark.parametrize(
    "code",
    [
        "from rag_harness_service import gateway\nx = gateway.client.GatewayModelProvider\n",
        "import rag_harness_service.gateway\n"
        "x = rag_harness_service.gateway.client.GatewayModelProvider\n",
    ],
)
def test_seam_the_class_is_not_reachable_by_attribute_chain_outside_the_container(
    tree: Path, code: str
) -> None:
    inject(tree, OTHER, code)
    assert flagged(tree, g11_seam_violations, OTHER)
    inject(tree, "container.py", code)  # the container may read the public name this way
    assert {v.path for v in g11_seam_violations(tree)} == {OTHER}


def test_the_seam_exports_only_its_class_and_its_helpers_are_private() -> None:
    assert module_all(SRC_ROOT, CLIENT) == ["GatewayModelProvider"]
    tree = ast.parse((SRC_ROOT / CLIENT).read_text(encoding="utf-8"))
    public = {
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
        and not node.name.startswith("_")
    }
    constants = {
        t.id
        for node in tree.body
        if isinstance(node, ast.Assign)
        for t in node.targets
        if isinstance(t, ast.Name) and not t.id.startswith("_")
    }
    assert public == {"GatewayModelProvider"}
    assert constants == set()


def test_module_all_reports_a_missing_or_wrong_export_list(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("__all__ = ['A', 'B']\n", encoding="utf-8")
    assert module_all(tmp_path, "a.py") is None
    assert module_all(tmp_path, "b.py") == ["A", "B"]


# ---- G4 --------------------------------------------------------------------------------------

PYPROJECT_OK = '[project]\nname = "x"\ndependencies = ["openai==2.0.0", "httpx>=0.28"]\n'
LOCK_OK = '[[package]]\nname = "openai"\nversion = "2.0.0"\n'


def test_g4_passes_on_an_allowed_set() -> None:
    assert g4_dependency_violations(PYPROJECT_OK, LOCK_OK) == []
    assert g4_dependency_violations(PYPROJECT_OK, None) == []


@pytest.mark.parametrize("name", sorted(DEPENDENCIES_PIN))
def test_g4_each_forbidden_dependency_fails_declared_and_locked(name: str) -> None:
    declared = f'[project]\ndependencies = ["{name}>=1"]\n'
    assert g4_dependency_violations(declared, LOCK_OK) == [f"G4 pyproject.toml declares {name}"]
    lock = LOCK_OK + f'\n[[package]]\nname = "{name}"\nversion = "1.0"\n'
    assert g4_dependency_violations(PYPROJECT_OK, lock) == [f"G4 uv.lock resolves {name}"]


@pytest.mark.parametrize(
    "requirement",
    ["Boto3>=1", "  boto3", "boto3[x]==1", "boto3;python_version>'3'", "boto3 @ https://x/y.whl"],
)
def test_g4_requirement_spellings(requirement: str) -> None:
    pyproject = f'[project]\ndependencies = ["{requirement}"]\n'
    assert g4_dependency_violations(pyproject, None) == ["G4 pyproject.toml declares boto3"]


@pytest.mark.parametrize(
    "pyproject",
    [
        '[project]\ndependencies = ["google_genai"]\n',
        "[project]\ndependencies = [\"langchain-aws ; python_version > '3.9'\"]\n",
        '[project]\ndependencies = ["litellm[proxy]==1.0"]\n',
        '[project]\ndependencies = []\n[project.optional-dependencies]\nx = ["anthropic"]\n',
        "[project]\ndependencies = []\n[dependency-groups]\n"
        'dev = ["botocore", {include-group = "o"}]\n',
        '[project]\ndependencies = []\n[tool.uv]\ndev-dependencies = ["cohere>=5"]\n',
        "[project\n",
    ],
)
def test_g4_fails_on_a_forbidden_declared_dependency_in_any_section(pyproject: str) -> None:
    assert g4_dependency_violations(pyproject, LOCK_OK)


@pytest.mark.parametrize("name", ["langchain_aws", "Anthropic", "google.genai"])
def test_g4_normalizes_locked_package_names(name: str) -> None:
    lock = LOCK_OK + f'\n[[package]]\nname = "{name}"\nversion = "1.0"\n'
    problems = g4_dependency_violations(PYPROJECT_OK, lock)
    assert problems and all("uv.lock" in p for p in problems)


def test_g4_fails_on_an_unparseable_lock() -> None:
    assert g4_dependency_violations(PYPROJECT_OK, "[[package\n")


@pytest.mark.parametrize(
    ("module", "internal"),
    [
        ("rag_harness_service", True),
        ("rag_harness_service.core.settings", True),
        ("rag_harness_service_extras", False),
        ("rag_harness_serviceful.client", False),
    ],
)
def test_a_lookalike_package_name_is_third_party(module: str, internal: bool) -> None:
    assert gate.in_package(module) is internal
