"""M2 (KHI-1534): nothing under src/ may name what belongs in a Gateway profile.

A model id, a served-model name, a provider host or a model family named in the service source is
a place a profile swap would need a code change. The markers come FROM the profile files
themselves (every `litellm_params.model`, minus its `openai/` or `bedrock/` routing prefix), so a
new profile adds its own markers with no edit here, plus the provider hosts of the GW5 gate
(tests/modelpathgate.PROVIDER_HOSTS) and a list of model-family names. Every text file under src/
is scanned, comments and docstrings included (the prompts are Markdown).
"""

from pathlib import Path

import pytest

from tests.core.test_core_gateway_config import CONFIG_PATH, EXAMPLE_PATH, LITELLM_DIR, load
from tests.modelpathgate import PROVIDER_HOSTS, SRC_ROOT

# Model families and gateway-side technology that only a profile should name. `bedrock` is the
# provider: the service reaches it through the Gateway and never by name.
FAMILIES = (
    "claude",
    "anthropic",
    "haiku",
    "sonnet",
    "opus",
    "qwen",
    "bge-m3",
    "titan",
    "llama",
    "mistral",
    "gemma",
    "gpt-",
    "bedrock",
    "vllm",
)
ROUTING_PREFIXES = ("bedrock/converse/", "bedrock/", "openai/")
SCANNED_SUFFIXES = {
    ".py",
    ".md",
    ".mako",
    ".sql",
    ".txt",
    ".yaml",
    ".yml",
    ".toml",
    ".json",
    ".ini",
}

# (file under src/, text that must be on the line). Every row must still match, so a row cannot
# outlive the line it excuses. Each is a NAME of a removed setting or a documentation example, not
# a model the service calls.
ALLOWED_LINES: tuple[tuple[str, str], ...] = (
    ("core/config.py", '"bedrock_endpoint_url"'),
    ("core/config.py", '"bedrock_use_fips"'),
    ("gateway/embeddings.py", "e.g. Qwen3:"),
)


def profile_files() -> list[Path]:
    """Every profile: the default config and each `config.*.yaml` / `config.*.example.yaml`."""
    return sorted({CONFIG_PATH, EXAMPLE_PATH, *LITELLM_DIR.glob("config.*yaml")})


def model_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    for entry in load(path)["model_list"]:
        model = entry["litellm_params"]["model"]
        for prefix in ROUTING_PREFIXES:
            if model.startswith(prefix):
                model = model[len(prefix) :]
                break
        ids.add(model.lower())
    return ids


def profile_markers() -> set[str]:
    ids = {model for path in profile_files() for model in model_ids(path)}
    return {*ids, *FAMILIES, *(host.lower() for host in PROVIDER_HOSTS)}


def source_files(root: Path) -> list[Path]:
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix in SCANNED_SUFFIXES and "__pycache__" not in path.parts
    )


def scan(root: Path, markers: set[str], allowed: tuple[tuple[str, str], ...]) -> list[str]:
    """Violations under `root` (a source package directory), including stale allowlist rows."""
    out: list[str] = []
    used: set[tuple[str, str]] = set()
    for path in source_files(root):
        relative = path.relative_to(root).as_posix()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            lowered = line.lower()
            hits = sorted(marker for marker in markers if marker in lowered)
            if not hits:
                continue
            excused = [row for row in allowed if row[0] == relative and row[1] in line]
            if excused:
                used.update(excused)
                continue
            out.append(f"{relative}:{number}: names {hits} (a profile owns this, not the service)")
    out.extend(f"stale allowlist row {row}" for row in allowed if row not in used)
    return out


def test_no_source_file_names_a_profile_model_a_provider_host_or_a_model_family():
    assert scan(SRC_ROOT, profile_markers(), ALLOWED_LINES) == []


def test_the_profile_files_found_include_the_default_and_the_cloud_example():
    assert {CONFIG_PATH, EXAMPLE_PATH} <= set(profile_files())


def test_the_markers_include_every_model_id_of_every_profile():
    markers = profile_markers()
    assert "bge-m3" in markers
    assert "us.anthropic.claude-haiku-4-5-20251001-v1:0" in markers
    assert "amazon.titan-embed-text-v2:0" in markers
    assert "qwen3.8-27b-nvfp4" in markers
    assert "api.openai.com" in markers and "amazonaws.com" in markers


# ---- the gate catches what it is for ----------------------------------------------------------


def package_with(tmp_path: Path, relative: str, text: str) -> Path:
    target = tmp_path / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize(
    "marker",
    sorted(
        {m for path in profile_files() for m in model_ids(path)}
        | {
            "claude-3",
            "Qwen3",
            "BGE-M3",
            "api.openai.com",
            "bedrock-runtime.us-east-1.amazonaws.com",
        }
    ),
)
@pytest.mark.parametrize(
    ("relative", "template"),
    [
        ("services/x.py", 'MODEL = "{marker}"\n'),
        ("services/x.py", "# talks to {marker}\n"),
        ("services/x.py", 'def f():\n    """Uses {marker}."""\n'),
        ("harness/prompts/x.md", "You are {marker}.\n"),
        ("services/x.yaml", "model: {marker}\n"),
    ],
)
def test_the_gate_flags_a_marker_in_code_a_comment_a_docstring_a_prompt_and_a_data_file(
    tmp_path, marker, relative, template
):
    root = package_with(tmp_path, relative, template.format(marker=marker))

    violations = scan(root, profile_markers(), ())

    assert violations and relative in violations[0]


def test_the_gate_is_case_insensitive(tmp_path):
    root = package_with(tmp_path, "a.py", "X = 'QWEN3.8-27B-NVFP4'\n")
    assert scan(root, profile_markers(), ())


def test_the_gate_leaves_alias_names_and_ordinary_text_alone(tmp_path):
    root = package_with(
        tmp_path,
        "a.py",
        'ALIASES = ("fast", "smart", "embed")\n# The Gateway config picks the model.\n',
    )
    assert scan(root, profile_markers(), ()) == []


def test_a_new_profile_adds_its_own_markers_without_an_edit_here(tmp_path, monkeypatch):
    extra = tmp_path / "config.extra.example.yaml"
    extra.write_text(
        "model_list:\n"
        "  - model_name: fast\n"
        "    litellm_params: {model: 'openai/zz-served-name-9'}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "tests.core.test_core_profile_source_gate.profile_files",
        lambda: [CONFIG_PATH, EXAMPLE_PATH, extra],
    )
    root = package_with(tmp_path / "src", "a.py", "MODEL = 'zz-served-name-9'\n")

    assert scan(root, profile_markers(), ())


def test_an_allowlist_row_excuses_only_its_own_file_and_line(tmp_path):
    root = package_with(tmp_path, "core/config.py", 'X = "bedrock_endpoint_url"\n')
    row = (("core/config.py", '"bedrock_endpoint_url"'),)

    assert scan(root, profile_markers(), row) == []
    other_file = package_with(tmp_path / "o", "core/other.py", 'X = "bedrock_endpoint_url"\n')
    assert scan(other_file, profile_markers(), row)
    other_line = package_with(
        tmp_path / "p", "core/config.py", 'X = "bedrock_endpoint_url"\nY = "claude"\n'
    )
    assert len([v for v in scan(other_line, profile_markers(), row) if "claude" in v]) == 1


def test_a_stale_allowlist_row_is_a_violation(tmp_path):
    root = package_with(tmp_path, "core/config.py", "X = 1\n")

    problems = scan(root, profile_markers(), (("core/config.py", "bedrock_endpoint_url"),))

    assert problems == ["stale allowlist row ('core/config.py', 'bedrock_endpoint_url')"]


def test_the_scan_skips_compiled_caches_and_unknown_suffixes(tmp_path):
    package_with(tmp_path, "__pycache__/a.txt", "claude\n")
    package_with(tmp_path, "a.bin", "claude\n")
    assert scan(tmp_path, profile_markers(), ()) == []


def test_the_allowlist_has_no_row_for_a_model_id(tmp_path):
    ids = {m for path in profile_files() for m in model_ids(path)}
    for _, text in ALLOWED_LINES:
        assert not any(model in text.lower() for model in ids)


def test_the_real_allowlist_lines_exist_in_the_real_source():
    for relative, text in ALLOWED_LINES:
        assert text in (SRC_ROOT / relative).read_text(encoding="utf-8")


def test_this_module_scans_every_text_file_type_in_the_source_tree():
    suffixes = {
        p.suffix for p in SRC_ROOT.rglob("*") if p.is_file() and "__pycache__" not in p.parts
    }
    assert suffixes <= SCANNED_SUFFIXES | {".pyc", ".typed"}, suffixes - SCANNED_SUFFIXES
