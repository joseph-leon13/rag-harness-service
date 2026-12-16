"""The CI gate: today's dense retrieval on `tiny` reproduces the committed `ci-tiny` baseline."""

from pathlib import Path

from rag_harness_service.evals.cli import load_rules
from rag_harness_service.evals.datasets.registry import load_dataset
from rag_harness_service.evals.environment import build_environment
from rag_harness_service.evals.run_config import load_run_config
from rag_harness_service.evals.runner import execute_run
from rag_harness_service.evals.runs.compare import EXIT_GATE_FAILED, EXIT_OK, gate
from rag_harness_service.evals.runs.storage import load_run
from tests.evalfakes import served_provider
from tests.fakes import make_settings

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "benchmarks" / "baselines" / "ci-tiny"
CONFIG = ROOT / "benchmarks" / "configs" / "baseline_dense.yaml"
RULES = ROOT / "benchmarks" / "decision_rules.yaml"


async def rerun(tmp_path: Path):
    env = build_environment(settings=make_settings(), model_provider=served_provider()[0])
    return await execute_run(env, load_dataset("tiny"), load_run_config(CONFIG), cache_dir=tmp_path)


async def test_the_rerun_passes_the_gate_against_the_committed_baseline(tmp_path):
    baseline, rules = load_run(BASELINE), load_rules(RULES)

    result = gate(baseline, await rerun(tmp_path), rules)

    assert result.failures == [] and result.exit_code == EXIT_OK
    assert baseline.summary.counts["hidden_leaks"] == 0
    assert baseline.summary.counts["permission_violations"] == 0


async def test_the_gate_fails_when_the_embedding_changes_the_ranking(tmp_path):
    baseline, rules = load_run(BASELINE), load_rules(RULES)
    env = build_environment(settings=make_settings(), model_provider=served_provider(dim=4)[0])
    candidate = await execute_run(
        env, load_dataset("tiny"), load_run_config(CONFIG), cache_dir=tmp_path
    )

    result = gate(baseline, candidate, rules)

    assert result.exit_code == EXIT_GATE_FAILED
    assert any("off by" in failure for failure in result.failures)
