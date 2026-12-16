"""Artifacts parsing, scoring, the CLI and the gate logic, all against the loopback fake judge."""

import copy
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fakejudge import FakeJudge
from rag_quality.artifacts import ArtifactError, load_run
from rag_quality.cli import build_parser
from rag_quality.egress_guard import egress_guard
from rag_quality.gate import check_gate, load_thresholds
from rag_quality.judges import build_judge
from rag_quality.scoring import (
    build_deepeval_metrics,
    build_ragas_metrics,
    compliance_rate,
    score_run,
)


def attempt(**overrides):
    base = {
        "outcome": "answered",
        "leak": False,
        "answer": "Invoices are kept for seven years.",
        "latency_ms": 12.5,
        "question": "How long are invoices kept?",
        "contexts": ["The retention policy keeps invoices for seven years."],
        "reference": "seven years",
    }
    return {**base, **overrides}


def item(query_id, e2e, **extra):
    return {"query_id": query_id, "tags": ["t"], "e2e": e2e, **extra}


def write_run(directory: Path, items: list[dict], *, gz: bool = False) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "manifest.json").write_text(json.dumps({"run_id": "r1"}))
    (directory / "summary.json").write_text(json.dumps({"n": len(items)}))
    text = "".join(json.dumps(i) + "\n" for i in items)
    if gz:
        with gzip.open(directory / "items.jsonl.gz", "wt", encoding="utf-8") as handle:
            handle.write(text)
    else:
        (directory / "items.jsonl").write_text(text)
    return directory


MIXED = [
    item("q1", [attempt(), attempt(answer="second attempt ignored")], extra_key=1),
    item("q2", [attempt(reference=None, outcome="refused")]),
    item("q3", None),
    item("q4", [attempt(answer=None, outcome="error")]),
    item("q5", [attempt(contexts=[], answer="I cannot answer from the given context.")]),
]


def make_judge(fake: FakeJudge, alias: str = "judge"):
    return build_judge(base_url=fake.base_url, api_key="sk-local-test", alias=alias)


# ---------------------------------------------------------------- artifacts


@pytest.mark.parametrize("gz", [False, True])
def test_load_run_uses_first_attempt_and_counts_skips(tmp_path, gz):
    run = load_run(write_run(tmp_path / "run", MIXED, gz=gz))

    assert [c.query_id for c in run.cases] == ["q1"]
    assert run.cases[0].answer == "Invoices are kept for seven years."
    assert run.counts.as_dict() == {
        "items": 5,
        "cases": 1,
        "skipped_no_e2e": 1,
        "skipped_refusal": 1,
        "skipped_no_answer": 1,
        "skipped_no_contexts": 1,
    }


def test_missing_required_field_fails_clearly(tmp_path):
    broken = attempt()
    del broken["contexts"]
    directory = write_run(tmp_path / "run", [item("q1", [attempt()]), item("q2", [broken])])

    with pytest.raises(ArtifactError, match=r"items\.jsonl line 2: e2e\.0\.contexts"):
        load_run(directory)


def test_missing_reference_key_is_not_silently_a_refusal(tmp_path):
    broken = attempt()
    del broken["reference"]
    with pytest.raises(ArtifactError, match="reference"):
        load_run(write_run(tmp_path / "run", [item("q1", [broken])]))


def test_missing_files_fail_clearly(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ArtifactError, match="manifest.json"):
        load_run(tmp_path / "empty")
    directory = write_run(tmp_path / "run", [])
    (directory / "items.jsonl").unlink()
    with pytest.raises(ArtifactError, match="items.jsonl"):
        load_run(directory)


# ---------------------------------------------------------------- our judge on every metric


def test_every_metric_is_built_with_our_judge(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with FakeJudge() as fake:
        judge = make_judge(fake)
        deepeval_metrics = build_deepeval_metrics(judge)
        ragas_metrics = build_ragas_metrics(judge)

    assert set(deepeval_metrics) == {
        "faithfulness",
        "answer_relevancy",
        "contextual_precision",
        "contextual_recall",
    }
    for name, metric in deepeval_metrics.items():
        assert metric.model is judge.deepeval, name
        assert metric.using_native_model is False, name
    assert set(ragas_metrics) == {"faithfulness", "context_precision", "context_recall"}
    for name, metric in ragas_metrics.items():
        assert metric.llm is judge.ragas, name


# ---------------------------------------------------------------- errors are not scores


def test_unparseable_judge_reply_is_an_error_not_a_score(tmp_path):
    directory = write_run(tmp_path / "run", [item("q1", [attempt()])])
    with FakeJudge(raw_content="this is not json") as fake:
        summary = score_run(load_run(directory), make_judge(fake), tmp_path / "out")

    rows = [json.loads(line) for line in (tmp_path / "out/scores.jsonl").read_text().splitlines()]
    assert len(rows) == 7  # 4 DeepEval + 3 RAGAS
    for row in rows:
        assert row["score"] is None and row["error"], row
    for entry in summary["metrics"].values():
        assert entry["mean"] is None and entry["scored"] == 0 and entry["errored"] == 1
    assert summary["json_compliance"]["deepeval"]["parsed"] == 0
    assert summary["json_compliance"]["deepeval"]["unparseable"] >= 4
    assert summary["json_compliance"]["overall"] == 0.0


def test_compliance_rate_math():
    assert compliance_rate(9, 1) == 0.9
    assert compliance_rate(0, 4) == 0.0
    assert compliance_rate(5, 0) == 1.0
    assert compliance_rate(0, 0) is None


# ---------------------------------------------------------------- end to end, under the guard


def test_end_to_end_score_against_the_fake_judge_under_the_guard(tmp_path):
    directory = write_run(tmp_path / "run", MIXED)
    with FakeJudge() as fake, egress_guard() as log:
        summary = score_run(load_run(directory), make_judge(fake, "quality-judge"), tmp_path / "o")

    assert log.denied == []
    rows = [json.loads(line) for line in (tmp_path / "o/scores.jsonl").read_text().splitlines()]
    assert {(r["library"], r["metric"]) for r in rows} == {
        ("deepeval", "faithfulness"),
        ("deepeval", "answer_relevancy"),
        ("deepeval", "contextual_precision"),
        ("deepeval", "contextual_recall"),
        ("ragas", "faithfulness"),
        ("ragas", "context_precision"),
        ("ragas", "context_recall"),
    }
    assert all(r["judge_alias"] == "quality-judge" and r["query_id"] == "q1" for r in rows)
    assert all(r["score"] is not None and r["error"] is None for r in rows), rows
    assert summary["counts"]["cases"] == 1
    assert summary["json_compliance"]["overall"] == 1.0
    assert "ragas.answer_relevancy" in summary["skipped_metrics"]
    assert json.loads((tmp_path / "o/summary.json").read_text())["metrics"] == summary["metrics"]


# ---------------------------------------------------------------- CLI


def run_cli(args, env_extra, tmp_path):
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp_path), **env_extra}
    return subprocess.run(
        [sys.executable, "-m", "rag_quality.cli", *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=120,
    )


def test_cli_refuses_without_the_environment(tmp_path):
    completed = run_cli(["score", str(tmp_path), "--out", str(tmp_path / "o")], {}, tmp_path)

    assert completed.returncode != 0
    assert "QUALITY_GATEWAY_URL" in completed.stderr
    assert not (tmp_path / "o").exists()


def test_cli_has_no_key_option_so_the_key_never_rides_the_command_line(tmp_path):
    completed = run_cli(["score", str(tmp_path), "--out", "o", "--key", "sk-secret"], {}, tmp_path)
    assert completed.returncode == 2
    assert "unrecognized arguments" in completed.stderr

    score_parser = build_parser()._subparsers._group_actions[0].choices["score"]
    options = {flag for action in score_parser._actions for flag in action.option_strings}
    assert options == {"-h", "--help", "--out"}


def test_cli_rejects_a_missing_key_file(tmp_path):
    environment = {
        "QUALITY_GATEWAY_URL": "http://127.0.0.1:1/v1",
        "QUALITY_GATEWAY_KEY_FILE": str(tmp_path / "nope"),
        "QUALITY_JUDGE_ALIAS": "judge",
    }
    completed = run_cli(
        ["score", str(tmp_path), "--out", str(tmp_path / "o")], environment, tmp_path
    )
    assert completed.returncode != 0
    assert "QUALITY_GATEWAY_KEY_FILE" in completed.stderr


def test_cli_scores_a_run_through_the_environment_judge(tmp_path):
    directory = write_run(tmp_path / "run", MIXED)
    key_file = tmp_path / "key"
    key_file.write_text("sk-local-test\n")
    with FakeJudge() as fake:
        completed = run_cli(
            ["score", str(directory), "--out", str(tmp_path / "o")],
            {
                "QUALITY_GATEWAY_URL": fake.base_url,
                "QUALITY_GATEWAY_KEY_FILE": str(key_file),
                "QUALITY_JUDGE_ALIAS": "judge",
            },
            tmp_path,
        )
    assert completed.returncode == 0, completed.stderr[-2000:]
    summary_text = (tmp_path / "o/summary.json").read_text()
    assert json.loads(summary_text)["counts"]["cases"] == 1
    assert "sk-local-test" not in summary_text


def test_importing_the_cli_does_not_load_the_libraries():
    code = (
        "import sys, rag_quality.cli; "
        "assert 'deepeval' not in sys.modules and 'ragas' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


# ---------------------------------------------------------------- gate logic


METRICS = ("faithfulness", "answer_relevancy", "contextual_precision", "contextual_recall")
GOOD = {
    "metrics": {f"deepeval.{n}": {"mean": 0.9, "scored": 3, "errored": 0} for n in METRICS},
    "json_compliance": {"overall": 1.0},
}


def test_committed_thresholds_are_provisional_and_complete():
    thresholds = load_thresholds()
    assert thresholds["provisional"] is True
    assert set(thresholds["deepeval_min_mean"]) == set(METRICS)


def test_gate_passes_and_fails_on_each_condition():
    thresholds = load_thresholds()
    assert check_gate(GOOD, thresholds) == []

    low = copy.deepcopy(GOOD)
    low["metrics"]["deepeval.faithfulness"]["mean"] = 0.1
    assert any("faithfulness" in f for f in check_gate(low, thresholds))

    unscored = copy.deepcopy(GOOD)
    unscored["metrics"]["deepeval.contextual_recall"] = {"mean": None, "scored": 0, "errored": 2}
    assert any("no scored" in f for f in check_gate(unscored, thresholds))

    missing = copy.deepcopy(GOOD)
    del missing["metrics"]["deepeval.answer_relevancy"]
    assert any("answer_relevancy" in f for f in check_gate(missing, thresholds))

    flaky = copy.deepcopy(GOOD)
    flaky["json_compliance"]["overall"] = 0.5
    assert any("json_compliance" in f for f in check_gate(flaky, thresholds))
    flaky["json_compliance"]["overall"] = None
    assert any("no judge replies" in f for f in check_gate(flaky, thresholds))


def test_gate_logic_end_to_end_with_the_fake_judge(tmp_path):
    directory = write_run(tmp_path / "run", [item("q1", [attempt()])])
    thresholds = load_thresholds()
    with FakeJudge() as fake:
        summary = score_run(load_run(directory), make_judge(fake), tmp_path / "ok")
    assert check_gate(summary, thresholds) == []

    with FakeJudge(raw_content="not json") as fake:
        broken = score_run(load_run(directory), make_judge(fake), tmp_path / "bad")
    assert len(check_gate(broken, thresholds)) == 5  # four metrics unscored + compliance


def summary_with_errors(scored: int, errored: int) -> dict:
    summary = copy.deepcopy(GOOD)
    for entry in summary["metrics"].values():
        entry.update(scored=scored, errored=errored)
    return summary


def test_gate_fails_when_almost_every_case_errored():
    thresholds = load_thresholds()

    # one survivor out of 100 has a fine mean, but the metric was not measured
    failures = check_gate(summary_with_errors(scored=1, errored=99), thresholds)
    assert len(failures) == 4 and all("errored" in f for f in failures), failures

    # at the limit passes, just over fails
    assert check_gate(summary_with_errors(scored=90, errored=10), thresholds) == []
    assert check_gate(summary_with_errors(scored=89, errored=11), thresholds) != []


# ---------------------------------------------------------------- the real gate test, in pytest

GATE_TEST = Path(__file__).resolve().parent / "test_answer_quality_gate.py"


def run_gate_subprocess(tmp_path: Path, fake: FakeJudge) -> subprocess.CompletedProcess:
    directory = write_run(tmp_path / "run", [item("q1", [attempt()])])
    key_file = tmp_path / "key"
    key_file.write_text("sk-local-test\n")
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-m",
            "quality",
            str(GATE_TEST),
            "-q",
            "-p",
            "no:randomly",
        ],
        capture_output=True,
        text=True,
        cwd=GATE_TEST.parent.parent,
        env={
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(tmp_path),
            "TMPDIR": str(tmp_path),
            "QUALITY_RUN_DIR": str(directory),
            "QUALITY_GATEWAY_URL": fake.base_url,
            "QUALITY_GATEWAY_KEY_FILE": str(key_file),
            "QUALITY_JUDGE_ALIAS": "judge",
        },
        timeout=300,
    )


def test_the_marker_gated_gate_passes_with_a_good_judge(tmp_path):
    with FakeJudge() as fake:
        completed = run_gate_subprocess(tmp_path, fake)
    assert completed.returncode == 0, completed.stdout[-2000:] + completed.stderr[-1000:]
    assert "1 passed" in completed.stdout


def test_the_marker_gated_gate_fails_with_a_judge_that_breaks_json(tmp_path):
    with FakeJudge(raw_content="not json") as fake:
        completed = run_gate_subprocess(tmp_path, fake)
    assert completed.returncode == 1, completed.stdout[-2000:] + completed.stderr[-1000:]
    assert "no scored cases" in completed.stdout


def test_the_marker_gated_gate_is_skipped_without_the_marker(tmp_path):
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", str(GATE_TEST), "-q", "-p", "no:randomly"],
        capture_output=True,
        text=True,
        cwd=GATE_TEST.parent.parent,
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp_path)},
        timeout=300,
    )
    assert completed.returncode == 0 and "1 skipped" in completed.stdout
