"""Nothing leaves the machine, the judge is always explicit, and the service is never imported.

The end-to-end checks run `egress_probe.py` in a fresh interpreter (each library caches its
settings at import), against a loopback fake judge:
- local mode: both libraries score through our judge, nothing is refused, nothing is written
  outside the build directory;
- control mode (telemetry switches on): the guard must refuse both libraries' telemetry hosts,
  which proves the guard is what keeps them in.
"""

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fakejudge import FakeJudge
from rag_quality import local_only
from rag_quality.egress_guard import EgressDenied, egress_guard

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
PROBE = HERE / "egress_probe.py"


def run_probe(mode: str, tmp_path: Path) -> tuple[dict, FakeJudge, Path, Path, Path]:
    home, work, build = tmp_path / "home", tmp_path / "work", tmp_path / "build"
    for folder in (home, work, build):
        folder.mkdir()
    with FakeJudge() as fake:
        completed = subprocess.run(
            [sys.executable, str(PROBE), mode, fake.base_url, str(build)],
            cwd=work,
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(home)},
            capture_output=True,
            text=True,
            timeout=240,
        )
    assert completed.returncode == 0, completed.stderr[-2000:]
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    return result, fake, home, work, build


def entries_under(folder: Path) -> list[str]:
    """Every file AND directory: an empty stray folder counts too."""
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*"))


def test_both_libraries_score_through_our_judge_and_nothing_leaves(tmp_path):
    result, fake, home, work, _build = run_probe("local", tmp_path)

    assert result["denied"] == []
    assert result["deepeval"] is not None and result["ragas"] is not None
    assert len(fake.requests) >= 2  # at least one call from each library
    for request in fake.requests:
        assert request["model"] == "judge"
        assert request["response_format"]["type"] == "json_schema"
    # Every file either library writes stays in the build directory.
    assert entries_under(home) == []
    assert entries_under(work) == []


def test_positive_control_the_guard_catches_both_libraries_telemetry(tmp_path):
    result, _fake, _home, _work, _build = run_probe("control", tmp_path)

    denied = " ".join(result["denied"])
    assert "posthog.com" in denied  # DeepEval's usage events
    assert "explodinggradients.com" in denied  # RAGAS's usage events


@pytest.mark.parametrize(
    "name",
    [
        "CONFIDENT_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "USE_LOCAL_MODEL",
        "USE_AZURE_OPENAI",
        "USE_GEMINI_MODEL",
        "DEEPEVAL_UPDATE_WARNING_OPT_IN",
        "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING_V2",
    ],
)
def test_an_environment_that_routes_to_a_hosted_service_is_refused(name, tmp_path, monkeypatch):
    monkeypatch.setenv(name, "x")
    with pytest.raises(RuntimeError, match=name):
        local_only.apply(tmp_path)


def test_unrelated_and_empty_variables_are_not_refused():
    assert local_only.forbidden_set({"USE_CCACHE": "1", "USER": "me", "OPENAI_API_KEY": " "}) == []


def test_the_local_environment_is_pinned_exactly():
    """Every switch, pinned: dropping one (or `RAGAS_DO_NOT_TRACK=1`, which does not work) fails."""
    assert local_only.local_only_environment(Path("/build")) == {
        "DEEPEVAL_TELEMETRY_OPT_OUT": "1",
        "DEEPEVAL_DISABLE_DOTENV": "1",
        "DEEPEVAL_NO_INSPECT_PROMPT": "1",
        "DEEPEVAL_AUTO_TRACE": "0",
        "DEEPEVAL_CACHE_FOLDER": "/build/deepeval-cache",
        "DEEPEVAL_RESULTS_FOLDER": "/build/deepeval-results",
        "DEEPEVAL_HOME": "/build/deepeval-home",
        "RAGAS_DO_NOT_TRACK": "true",
        "XDG_DATA_HOME": "/build/xdg-data",
        "TIKTOKEN_CACHE_DIR": "/build/tiktoken",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }


def test_deepevals_pytest_plugin_is_switched_off():
    """It would import deepeval before conftest sets the environment."""
    import sys

    assert "deepeval.plugins.plugin" not in sys.modules


def test_the_guard_refuses_other_hosts_and_allows_loopback():
    import socket

    with egress_guard(allowed_hosts=["gateway"]) as log:
        with pytest.raises(EgressDenied):
            socket.getaddrinfo("example.org", 443)
        raw = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with pytest.raises(EgressDenied):
                raw.connect(("192.0.2.1", 443))  # an address, no lookup: the connect check
        finally:
            raw.close()
        socket.getaddrinfo("localhost", 80)
    assert log.denied == ["resolve example.org", "connect 192.0.2.1"]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"base_url": "", "api_key": "k", "alias": "judge"}, "base_url"),
        ({"base_url": "ftp://gw/v1", "api_key": "k", "alias": "judge"}, "http"),
        ({"base_url": "http://u:p@gw/v1", "api_key": "k", "alias": "judge"}, "credentials"),
        ({"base_url": "http://gw:4000", "api_key": "k", "alias": "judge"}, "/v1"),
        ({"base_url": "http://gw:4000/v1", "api_key": "", "alias": "judge"}, "key"),
        ({"base_url": "http://gw:4000/v1", "api_key": "k", "alias": "gpt-4o-mini"}, "alias"),
        ({"base_url": "http://gw:4000/v1", "api_key": "k", "alias": "o3"}, "alias"),
        ({"base_url": "https://api.openai.com/v1", "api_key": "k", "alias": "judge"}, "Gateway"),
        (
            {"base_url": "https://x.openai.azure.com/v1", "api_key": "k", "alias": "judge"},
            "Gateway",
        ),
        ({"base_url": "https://api.anthropic.com/v1", "api_key": "k", "alias": "judge"}, "Gateway"),
    ],
)
def test_the_judge_factory_refuses_anything_but_an_explicit_gateway_alias(kwargs, message):
    from rag_quality.judges import build_judge

    with pytest.raises(ValueError, match=message):
        build_judge(**kwargs)


def test_the_judge_reports_its_alias_not_a_hosted_model():
    from rag_quality.judges import build_judge

    judge = build_judge(base_url="http://127.0.0.1:9/v1", api_key="k", alias="smart")
    assert judge.deepeval.get_model_name() == "gateway:smart"


def test_this_package_never_imports_the_service():
    offenders = []
    for path in sorted((PROJECT / "src").rglob("*.py")) + sorted(HERE.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            offenders += [f"{path.name}: {n}" for n in names if n.startswith("rag_harness_service")]
    assert offenders == []
