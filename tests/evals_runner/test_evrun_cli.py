"""The `rag-eval` command line: arguments, exit codes and the files it writes. No Gateway, no
network: a fake model provider is injected through `main(model_provider=...)`."""

import json
import shutil
from pathlib import Path

import pytest

from rag_harness_service.evals import cli
from rag_harness_service.evals.runs.storage import load_run
from tests.evalfakes import served_provider
from tests.fakes import FakeModelProvider

ROOT = Path(__file__).resolve().parents[2]
CONFIG = str(ROOT / "benchmarks" / "configs" / "baseline_dense.yaml")
BASELINE = ROOT / "benchmarks" / "baselines" / "ci-tiny"


@pytest.fixture
def env_file(tmp_path):
    path = tmp_path / ".env.eval"
    path.write_text("EMBEDDING_ALIAS=embed\n", encoding="utf-8")
    return path


def command(tmp_path, env_file, *argv):
    return [
        "--env-file",
        str(env_file),
        "--cache-dir",
        str(tmp_path / "cache"),
        *argv,
    ]


def run_main(argv, provider=None):
    return cli.main(argv, model_provider=provider)


def run_tiny(tmp_path, env_file, capsys):
    code = run_main(
        command(tmp_path, env_file, "run", "--dataset", "tiny", "--config", CONFIG),
        served_provider()[0],
    )
    out = capsys.readouterr().out
    assert code == 0, out
    return Path(out.split("run written: ")[1].splitlines()[0])


def test_datasets_list_names_every_registered_dataset(tmp_path, env_file, capsys):
    assert run_main(command(tmp_path, env_file, "datasets", "list")) == 0

    out = capsys.readouterr().out
    for name in ("scifact", "nfcorpus", "fiqa", "synthetic-tech", "tiny"):
        assert name in out
    assert "committed fixture" in out and "not cached" in out


@pytest.mark.parametrize("names", [["tiny"], ["nope"], ["scifact", "synthetic-tech"]])
def test_fetching_something_that_cannot_be_downloaded_is_refused_before_any_download(
    tmp_path, env_file, capsys, names
):
    with pytest.raises(SystemExit) as caught:
        run_main(command(tmp_path, env_file, "datasets", "fetch", *names))

    assert caught.value.code == 2
    assert not (tmp_path / "cache" / "datasets").exists()


def test_synth_generate_is_seeded_and_the_output_loads(tmp_path, env_file, capsys):
    from rag_harness_service.evals.datasets.registry import load_dataset

    first, second = tmp_path / "one", tmp_path / "two"
    assert (
        run_main(
            command(tmp_path, env_file, "synth", "generate", "--seed", "7", "--out", str(first))
        )
        == 0
    )
    assert (
        run_main(
            command(tmp_path, env_file, "synth", "generate", "--seed", "7", "--out", str(second))
        )
        == 0
    )
    other = tmp_path / "three"
    run_main(command(tmp_path, env_file, "synth", "generate", "--seed", "8", "--out", str(other)))

    assert (first / "documents.jsonl").read_bytes() == (second / "documents.jsonl").read_bytes()
    assert (first / "documents.jsonl").read_bytes() != (other / "documents.jsonl").read_bytes()
    dataset = load_dataset("synthetic-tech", split="test", root=first)
    assert dataset.queries and dataset.lifecycle


def test_run_writes_the_three_artifacts_under_the_cache(tmp_path, env_file, capsys):
    directory = run_tiny(tmp_path, env_file, capsys)

    assert directory.is_relative_to(tmp_path / "cache" / "runs" / "tiny")
    assert sorted(p.name for p in directory.iterdir()) == [
        "items.jsonl",
        "manifest.json",
        "summary.json",
    ]
    run = load_run(directory)
    assert run.summary.counts["hidden_leaks"] == 0 and len(run.items) == 9
    assert (tmp_path / "cache" / "embeddings.sqlite").is_file()


def test_run_limit_and_split(tmp_path, env_file, capsys):
    code = run_main(
        command(
            tmp_path,
            env_file,
            "run",
            "--dataset",
            "tiny",
            "--split",
            "tune",
            "--limit",
            "2",
            "--config",
            CONFIG,
            "--no-embedding-cache",
        ),
        served_provider()[0],
    )

    out = capsys.readouterr().out
    assert code == 0
    run = load_run(Path(out.split("run written: ")[1].splitlines()[0]))
    assert (run.manifest.dataset.split, len(run.items)) == ("tune", 2)
    assert not (tmp_path / "cache" / "embeddings.sqlite").exists()


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "--dataset", "nope", "--config", CONFIG],
        ["run", "--dataset", "scifact", "--config", CONFIG],  # not cached
        ["run", "--dataset", "tiny", "--config", "/missing.yaml"],
        ["run", "--dataset", "tiny", "--split", "dev", "--config", CONFIG],
    ],
)
def test_a_run_that_cannot_start_is_refused_with_exit_2(tmp_path, env_file, capsys, argv):
    with pytest.raises(SystemExit) as caught:
        run_main(command(tmp_path, env_file, *argv), served_provider()[0])

    assert caught.value.code == 2
    assert "rag-eval: error:" in capsys.readouterr().err


def test_a_run_against_a_database_that_is_not_an_eval_one_is_refused(tmp_path, env_file, capsys):
    env_file.write_text("DATABASE_URL=postgresql://rag_app@db.invalid:5432/rag\n", encoding="utf-8")

    with pytest.raises(SystemExit) as caught:
        run_main(
            command(
                tmp_path,
                env_file,
                "run",
                "--dataset",
                "tiny",
                "--config",
                CONFIG,
                "--backend",
                "postgres",
            ),
            served_provider()[0],
        )

    assert caught.value.code == 2 and "_eval" in capsys.readouterr().err


def test_compare_renders_both_formats_and_exits_zero(tmp_path, env_file, capsys):
    first = run_tiny(tmp_path, env_file, capsys)
    second = run_tiny(tmp_path / "again", env_file, capsys)

    assert run_main(command(tmp_path, env_file, "compare", str(first), str(second))) == 0
    assert "tiny (test)" in capsys.readouterr().out
    assert (
        run_main(
            command(tmp_path, env_file, "compare", str(first), str(second), "--format", "json")
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["dataset"] == "tiny"


def test_compare_refuses_runs_of_different_queries_with_exit_2(tmp_path, env_file, capsys):
    full = run_tiny(tmp_path, env_file, capsys)
    run_main(
        command(tmp_path, env_file, "run", "--dataset", "tiny", "--limit", "3", "--config", CONFIG),
        served_provider()[0],
    )
    partial = Path(capsys.readouterr().out.split("run written: ")[1].splitlines()[0])

    with pytest.raises(SystemExit) as caught:
        run_main(command(tmp_path, env_file, "compare", str(full), str(partial)))

    assert caught.value.code == 2 and "different query set" in capsys.readouterr().err


def test_freeze_publishes_a_baseline_and_never_overwrites_it(tmp_path, env_file, capsys):
    run = run_tiny(tmp_path, env_file, capsys)
    baselines = tmp_path / "baselines"
    argv = command(
        tmp_path, env_file, "freeze", str(run), "--name", "mine", "--baselines-dir", str(baselines)
    )

    assert run_main(argv) == 0
    assert sorted(p.name for p in (baselines / "mine").iterdir()) == [
        "items.jsonl.gz",
        "manifest.json",
        "summary.json",
    ]
    with pytest.raises(SystemExit) as caught:
        run_main(argv)
    assert caught.value.code == 2
    with pytest.raises(SystemExit):
        run_main(command(tmp_path, env_file, "freeze", str(run), "--name", "Bad Name"))


def test_gate_passes_for_the_committed_baseline_and_a_matching_candidate(
    tmp_path, env_file, capsys
):
    candidate = run_tiny(tmp_path, env_file, capsys)

    code = run_main(gate_argv(tmp_path, env_file, BASELINE, candidate))

    assert code == 0 and "gate: passed" in capsys.readouterr().out


def test_gate_can_rerun_the_baselines_dataset_itself(tmp_path, env_file, capsys):
    code = run_main(
        command(tmp_path, env_file, "gate", "--baseline", str(BASELINE), "--config", CONFIG),
        served_provider()[0],
    )

    assert code == 0 and "gate: passed" in capsys.readouterr().out


def gate_argv(tmp_path, env_file, baseline, candidate):
    return command(
        tmp_path,
        env_file,
        "gate",
        "--baseline",
        str(baseline),
        "--candidate",
        str(candidate),
        "--config",
        CONFIG,
    )


def test_gate_exits_1_when_the_candidate_was_run_under_another_config(tmp_path, env_file, capsys):
    other = tmp_path / "top5.yaml"
    other.write_text(Path(CONFIG).read_text().replace("top_k: 10", "top_k: 5"), encoding="utf-8")
    run_main(
        command(tmp_path, env_file, "run", "--dataset", "tiny", "--config", str(other)),
        served_provider()[0],
    )
    candidate = Path(capsys.readouterr().out.split("run written: ")[1].splitlines()[0])

    code = run_main(gate_argv(tmp_path, env_file, BASELINE, candidate))

    assert code == 1
    out = capsys.readouterr().out
    assert "config differs from the baseline" in out and "gate: FAILED" in out


def test_gate_refuses_a_baseline_whose_summary_disagrees_with_its_items(tmp_path, env_file, capsys):
    baseline = tmp_path / "baseline"
    shutil.copytree(BASELINE, baseline)
    summary = json.loads((baseline / "summary.json").read_text())
    summary["metrics"]["ndcg@10"]["mean"] = 0.123
    (baseline / "summary.json").write_text(json.dumps(summary))
    candidate = run_tiny(tmp_path, env_file, capsys)

    code = run_main(gate_argv(tmp_path, env_file, baseline, candidate))

    assert code == 2 and "disagrees" in capsys.readouterr().out


def test_doctor_passes_with_a_working_gateway(tmp_path, env_file, capsys):
    provider, _ = served_provider()

    assert run_main(command(tmp_path, env_file, "doctor"), provider) == 0

    out = capsys.readouterr().out
    assert "ok   environment" in out and "ok   gateway" in out
    assert provider.verified == [{"EMBEDDING_ALIAS": "embed"}]


def test_doctor_reports_a_gateway_that_does_not_verify(tmp_path, env_file, capsys):
    from rag_harness_service.core.exceptions import ServiceUnavailableError

    provider = FakeModelProvider(verify_error=ServiceUnavailableError("gateway is not ready"))

    assert run_main(command(tmp_path, env_file, "doctor"), provider) == 1

    assert "FAIL gateway or database: ServiceUnavailableError" in capsys.readouterr().out


def test_doctor_reports_a_missing_env_file(tmp_path, capsys):
    argv = ["--env-file", str(tmp_path / "absent"), "doctor"]

    assert run_main(argv, served_provider()[0]) == 2
    assert "FAIL environment" in capsys.readouterr().out


def test_doctor_reports_the_database_guard(tmp_path, env_file, capsys):
    env_file.write_text(
        "DATABASE_URL=postgresql://rag_app@db.invalid:5432/rag_test\n", encoding="utf-8"
    )

    code = run_main(
        command(tmp_path, env_file, "doctor", "--backend", "postgres"), served_provider()[0]
    )

    assert code == 2 and "_eval" in capsys.readouterr().out


def test_a_bug_that_raises_a_plain_value_error_keeps_its_traceback(tmp_path, env_file, monkeypatch):
    async def broken(*args, **kwargs):
        raise ValueError("a real bug, not a refusal")

    monkeypatch.setattr(cli, "execute_run", broken)

    with pytest.raises(ValueError, match="a real bug"):
        run_main(
            command(tmp_path, env_file, "run", "--dataset", "tiny", "--config", CONFIG),
            served_provider()[0],
        )


def test_a_locked_embedding_cache_is_a_refusal_with_a_hint(tmp_path, env_file, capsys, monkeypatch):
    import sqlite3

    from rag_harness_service.evals import runner
    from rag_harness_service.evals.embedding_cache import EmbeddingStore

    cache = tmp_path / "cache"
    EmbeddingStore(cache).close()  # the file and table exist
    holder = sqlite3.connect(cache / "embeddings.sqlite")
    holder.execute("BEGIN EXCLUSIVE")
    monkeypatch.setattr(
        runner, "EmbeddingStore", lambda directory: EmbeddingStore(directory, timeout=0.05)
    )
    try:
        with pytest.raises(SystemExit) as caught:
            run_main(
                command(tmp_path, env_file, "run", "--dataset", "tiny", "--config", CONFIG),
                served_provider()[0],
            )
    finally:
        holder.rollback()
        holder.close()

    assert caught.value.code == 2
    assert "another rag-eval run" in capsys.readouterr().err
