"""The CI gate of the default (hybrid) search: 54 multi-tenant questions with hidden documents,
embedded over HTTP by the fake model server, must reproduce the committed `ci-hybrid` baseline.

The vectors are a hashed bag of words, so the scores say nothing about a real model. They catch a
change in fusion, keyword search, permission filtering or the server's own determinism."""

import importlib.util
import json
import threading
import urllib.request
from collections.abc import Sequence
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings

from rag_harness_service.evals.cli import load_rules, main
from rag_harness_service.evals.datasets.registry import load_dataset
from rag_harness_service.evals.environment import build_environment
from rag_harness_service.evals.run_config import load_run_config
from rag_harness_service.evals.runner import execute_run
from rag_harness_service.evals.runs.compare import EXIT_GATE_FAILED, EXIT_OK, gate
from rag_harness_service.evals.runs.storage import load_run
from rag_harness_service.gateway.served_models import (
    MODEL_GROUP_HEADER,
    MODEL_ID_HEADER,
    MODEL_NAME_HEADER,
    note_response,
)
from tests.fakes import FakeModelProvider, make_settings

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "docker" / "fake-upstream" / "server.py"
BASELINE = ROOT / "benchmarks" / "baselines" / "ci-hybrid"
CONFIG = ROOT / "benchmarks" / "configs" / "hybrid_rrf.yaml"
DENSE_ONLY = ROOT / "benchmarks" / "configs" / "baseline_dense.yaml"
RULES = ROOT / "benchmarks" / "decision_rules.yaml"
MODEL = "FAKE-embed-no-model"


class FakeUpstreamEmbeddings(Embeddings):
    """Calls the fake server, and names the serving model as the Gateway in front of it does."""

    def __init__(self, port: int) -> None:
        self._url = f"http://127.0.0.1:{port}/v1/embeddings"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        request = urllib.request.Request(
            self._url,
            data=json.dumps({"model": MODEL, "input": texts}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.load(response)
        note_response(
            200,
            {
                MODEL_GROUP_HEADER: "embed",
                MODEL_ID_HEADER: "embed-FAKE-no-model-1",
                MODEL_NAME_HEADER: f"openai/{MODEL}",
            },
        )
        return [row["embedding"] for row in body["data"]]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


@pytest.fixture
def embeddings():
    spec = importlib.util.spec_from_file_location("fake_upstream", SERVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    server = module.build_server(port=0, embed_dim=1024, embed_model=MODEL)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield FakeUpstreamEmbeddings(server.server_address[1])
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


async def rerun(
    embeddings: Embeddings, tmp_path: Path, config: Path = CONFIG, overrides: Sequence[str] = ()
):
    env = build_environment(
        settings=make_settings(), model_provider=FakeModelProvider(embeddings=embeddings)
    )
    root = tmp_path / "synthetic-tech"
    if not root.exists():
        assert main(["synth", "generate", "--seed", "1", "--out", str(root)]) == EXIT_OK
    dataset = load_dataset("synthetic-tech", split="test", root=root)
    return await execute_run(
        env, dataset, load_run_config(config, list(overrides)), cache_dir=tmp_path
    )


async def test_hybrid_search_reproduces_the_committed_baseline(embeddings, tmp_path):
    baseline = load_run(BASELINE)

    result = gate(baseline, await rerun(embeddings, tmp_path), load_rules(RULES))

    assert result.failures == [] and result.exit_code == EXIT_OK
    assert baseline.summary.counts["queries"] == 54
    assert baseline.summary.counts["hidden_leaks"] == 0
    assert baseline.summary.counts["permission_violations"] == 0
    assert [m.model_id for m in baseline.manifest.served_models] == ["embed-FAKE-no-model-1"]


@pytest.mark.parametrize(
    ("config", "overrides"), [(CONFIG, ["retrieval.rrf_k=60"]), (DENSE_ONLY, [])]
)
async def test_the_gate_measures_a_change_in_the_search(embeddings, tmp_path, config, overrides):
    """`off by` is a moved metric; a changed config alone also fails, with another message."""
    baseline = load_run(BASELINE)

    result = gate(baseline, await rerun(embeddings, tmp_path, config, overrides), load_rules(RULES))

    assert result.exit_code == EXIT_GATE_FAILED
    assert any("off by" in failure for failure in result.failures)
