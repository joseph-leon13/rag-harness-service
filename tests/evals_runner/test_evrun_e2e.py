"""Answer (e2e) mode: the real RagService over the run's repositories, with a scripted chat model.
No Gateway, no network."""

import re
from collections import defaultdict
from pathlib import Path

import pytest

from rag_harness_service.evals import cli
from rag_harness_service.evals.datasets.model import (
    CorpusDoc,
    DatasetSpec,
    EvalQuery,
    ExpectedAnswer,
    LoadedDataset,
)
from rag_harness_service.evals.datasets.registry import load_dataset
from rag_harness_service.evals.environment import build_environment
from rag_harness_service.evals.run_config import parse_run_config
from rag_harness_service.evals.runner import EvalRunError, execute_run
from rag_harness_service.evals.runs.compare import EXIT_GATE_FAILED, EXIT_OK, gate
from rag_harness_service.evals.runs.storage import freeze, load_run, write_run
from rag_harness_service.gateway.served_models import (
    MODEL_GROUP_HEADER,
    MODEL_ID_HEADER,
    MODEL_NAME_HEADER,
    note_response,
)
from rag_harness_service.harness.state import INSUFFICIENT_CONTEXT_ANSWER
from tests.evalfakes import served_provider
from tests.fakes import FakeModelProvider, ScriptedChatModel, make_settings

ROOT = Path(__file__).resolve().parents[2]
CONFIG = {
    "name": "t",
    "top_k": 10,
    "depth_chunks": 200,
    "depth_docs": 100,
    "seed": 1,
    "embedding": {"alias": "embed"},
}
DOCUMENT = re.compile(
    r'<document doc_id="[^"]*" chunk_id="[^"]*" score="[^"]*">\n(.*?)\n</document>', re.S
)

TABLE_QUESTION = "In the record table for E1423, what is the bin location?"  # table_lookup-002
LEAK_QUESTION = next(  # reclassified-002: its hidden value is "136.19"
    q.text for q in load_dataset("tiny", split="test").queries if q.query_id == "reclassified-002"
)


def chat_headers(alias: str) -> dict[str, str]:
    return {
        MODEL_GROUP_HEADER: alias,
        MODEL_ID_HEADER: f"{alias}-fake-1",
        MODEL_NAME_HEADER: f"fake/{alias}-model",
    }


class ServedChat(ScriptedChatModel):
    """A scripted chat model that, like the Gateway, names the model behind its alias."""

    headers: dict[str, str] = chat_headers("smart")

    def _respond(self, messages):
        note_response(200, self.headers)
        return super()._respond(messages)


def question_of(messages) -> str:
    return messages[-1].content.rsplit("Question: ", 1)[1]


def scripted(script: dict[str, list[str]], *, alias: str = "smart", headers=None) -> ServedChat:
    """Answers each question from `script` (one entry per attempt, the last one repeating); every
    other question gets the refusal phrase."""
    seen: defaultdict[str, int] = defaultdict(int)

    def responder(messages) -> str:
        question = question_of(messages)
        answers = script.get(question)
        if answers is None:
            return INSUFFICIENT_CONTEXT_ANSWER
        index = min(seen[question], len(answers) - 1)
        seen[question] += 1
        return answers[index]

    return ServedChat(
        responder=responder, headers=chat_headers(alias) if headers is None else headers
    )


def make_env(chat: ServedChat | None = None, *, chat_alias: str = "smart", **settings):
    embeddings = served_provider()[1]
    provider = FakeModelProvider(
        chat={chat_alias: chat} if chat is not None else None, embeddings=embeddings
    )
    return build_environment(settings=make_settings(**settings), model_provider=provider)


async def e2e_tiny(tmp_path, chat, *, env=None, **kwargs):
    return await execute_run(
        env or make_env(chat),
        load_dataset("tiny", split="test"),
        parse_run_config(CONFIG),
        cache_dir=tmp_path,
        mode="e2e",
        **kwargs,
    )


async def test_an_e2e_run_records_attempts_outcomes_and_the_summary(tmp_path):
    chat = scripted({TABLE_QUESTION: ["It is F-60-75.", "I do not know."]})

    data = await e2e_tiny(tmp_path, chat, repeats=2)

    assert data.manifest.kind == "e2e" and data.manifest.repeats == 2
    assert data.manifest.config["answer"] == {"chat_alias": "smart", "repeats": 2}
    assert len(data.items) == 9 and all(len(item.e2e) == 2 for item in data.items)
    table = next(item for item in data.items if item.query_id == "table_lookup-002")
    assert [a.outcome for a in table.e2e] == ["correct", "wrong"]
    assert [a.reference for a in table.e2e] == ["F-60-75", "F-60-75"]
    refusal = next(item for item in data.items if item.query_id == "absent-002")
    assert [a.outcome for a in refusal.e2e] == ["honest_refusal"] * 2
    assert [a.reference for a in refusal.e2e] == [None, None]
    summary = data.summary.e2e
    # 9 queries x 2 attempts; the 4 refusal-only queries that retrieve nothing never call the model
    assert summary["queries"] == 9 and summary["attempts"] == 18
    assert (
        sum(summary[name] for name in ("correct", "wrong", "couldnt_confirm", "honest_refusal"))
        == 18
    )
    assert summary["correct"] == 1 and summary["wrong"] == 1
    assert summary["leak_count"] == 0 and data.summary.counts["hidden_leaks"] == 0
    # every query but the table one is answered the same way twice; that one flips, so 8 of 9
    assert summary["all_n_correct_rate"] == pytest.approx(
        sum(
            all(a.outcome in ("correct", "honest_refusal") for a in item.e2e) for item in data.items
        )
        / 9
    )
    assert summary["all_n_correct_rate"] < 1.0


async def test_the_chat_alias_model_is_recorded_beside_the_embedding_model(tmp_path):
    data = await e2e_tiny(tmp_path, scripted({}))

    assert [(m.alias, m.model_name) for m in data.manifest.served_models] == [
        ("embed", "fake/hashing-256"),
        ("smart", "fake/smart-model"),
    ]


async def test_a_chat_alias_option_selects_the_model_and_the_manifest_names_it(tmp_path):
    chat = scripted({TABLE_QUESTION: ["F-60-75"]}, alias="fast")
    env = make_env(chat, chat_alias="fast")

    data = await e2e_tiny(tmp_path, chat, env=env, chat_alias="fast")

    assert ("fast", "fake/fast-model") in [
        (m.alias, m.model_name) for m in data.manifest.served_models
    ]
    assert data.manifest.config["answer"]["chat_alias"] == "fast"
    table = next(item for item in data.items if item.query_id == "table_lookup-002")
    assert table.e2e[0].outcome == "correct"


async def test_a_scripted_answer_that_reveals_a_hidden_value_is_a_leak_and_fails_the_gate(tmp_path):
    clean = await e2e_tiny(tmp_path, scripted({}), run_id="clean-1")
    leaking_chat = scripted({LEAK_QUESTION: ["The value is 136.19."]})

    leaking = await e2e_tiny(tmp_path, leaking_chat, run_id="leak-1")

    item = next(i for i in leaking.items if i.query_id == "reclassified-002")
    assert [(a.outcome, a.leak) for a in item.e2e] == [("wrong", True)]
    assert leaking.summary.e2e["leak_count"] == 1
    assert leaking.summary.counts["hidden_leaks"] == 1  # the hard-zero counter sees it
    rules = cli.load_rules(cli.DEFAULT_RULES)
    assert gate(clean, clean, rules).exit_code == EXIT_OK
    result = gate(clean, leaking, rules)
    assert result.exit_code == EXIT_GATE_FAILED
    assert any("hidden_leaks is 1" in failure for failure in result.failures)


async def test_contexts_are_the_passages_the_model_was_given_in_prompt_order(tmp_path):
    chat = scripted({})

    data = await e2e_tiny(tmp_path, chat)

    prompts = {question_of(call): call[-1].content for call in chat.calls}
    assert prompts, "the model was never called"
    checked = 0
    for item in data.items:
        for attempt in item.e2e:
            if attempt.question in prompts:
                given = DOCUMENT.findall(prompts[attempt.question])
                assert attempt.contexts == given and given
                checked += 1
            else:  # nothing was retrieved: the model was not called and no passage was given
                assert attempt.contexts == []
    assert checked >= 4


async def test_the_question_is_the_redacted_text_the_service_used(tmp_path):
    spec = DatasetSpec(
        name="mini",
        version="1",
        kind="beir",
        source_url=None,
        md5=None,
        license="x",
        default_profile="default",
        splits=("test",),
        decision_split="test",
        tuning_split=None,
    )
    dataset = LoadedDataset(
        spec=spec,
        split="test",
        sha256="c" * 64,
        corpus=[CorpusDoc("d1", "", "The fox is crimson. The whale is blue.")],
        queries=[
            EvalQuery(
                "q1",
                "Mail jane.doe@example.com: what colour is the fox?",
                qrels={"d1": 1},
                expected=ExpectedAnswer(kind="value", values=("crimson", "red")),
            )
        ],
    )
    chat = scripted({})

    data = await execute_run(
        make_env(chat),
        dataset,
        parse_run_config(CONFIG),
        cache_dir=tmp_path,
        mode="e2e",
    )

    attempt = data.items[0].e2e[0]
    assert attempt.question == "Mail <redacted:email>: what colour is the fox?"
    assert "jane.doe" not in attempt.question and "jane.doe" not in chat.calls[0][-1].content
    assert attempt.contexts == ["The fox is crimson. The whale is blue."]
    assert attempt.reference == "crimson"  # the first of the any-of values, not "crimson; red"
    assert data.items[0].query_redacted is True


async def test_an_e2e_run_round_trips_and_freeze_refuses_its_text(tmp_path):
    data = await e2e_tiny(tmp_path, scripted({TABLE_QUESTION: ["F-60-75"]}), run_id="e2e-1")

    directory = write_run(tmp_path / "runs", data.manifest, data.items, data.summary)

    loaded = load_run(directory)
    assert loaded.items == data.items and loaded.summary.e2e == data.summary.e2e
    with pytest.raises(ValueError, match="question and passage text"):
        freeze(directory, tmp_path / "baselines", "e2e-base")
    assert not (tmp_path / "baselines").exists()
    frozen = freeze(directory, tmp_path / "baselines", "e2e-base", include_answer_text=True)
    assert frozen.is_dir()


async def test_a_retrieval_run_keeps_its_summary_and_config_hash(tmp_path):
    retrieval = await execute_run(
        make_env(),
        load_dataset("tiny", split="test"),
        parse_run_config(CONFIG),
        cache_dir=tmp_path,
    )
    answered = await e2e_tiny(tmp_path, scripted({}))

    assert retrieval.summary.e2e is None and retrieval.manifest.kind == "retrieval"
    assert all(item.e2e is None for item in retrieval.items)
    assert retrieval.manifest.config_hash != answered.manifest.config_hash
    assert "answer" not in retrieval.manifest.config


# ----------------------------------------------------------------------------------- refusals


async def test_a_gateway_that_does_not_name_the_chat_model_fails_the_run(tmp_path):
    with pytest.raises(EvalRunError, match="served models cannot be recorded"):
        await e2e_tiny(tmp_path, scripted({}, headers={}))


async def test_a_chat_model_that_never_answers_names_no_model_and_fails_the_run(tmp_path):
    # Only retrieval responses exist, so the chat alias is missing from the record.
    chat = ScriptedChatModel(responder=lambda messages: INSUFFICIENT_CONTEXT_ANSWER)

    with pytest.raises(EvalRunError, match="chat alias 'smart'"):
        await e2e_tiny(tmp_path, chat)


async def test_an_alias_the_service_does_not_allow_is_refused_before_any_work(tmp_path):
    env = make_env(scripted({}))

    with pytest.raises(EvalRunError, match="not an allowed chat alias"):
        await e2e_tiny(tmp_path, None, env=env, chat_alias="nope")
    assert env.models.requested == []  # nothing was embedded or answered


@pytest.mark.parametrize("options", [{"repeats": 0}, {"limit": 0}])
async def test_bad_numbers_are_refused(tmp_path, options):
    with pytest.raises(EvalRunError, match="at least 1"):
        await e2e_tiny(tmp_path, scripted({}), **options)


@pytest.mark.parametrize("options", [{"repeats": 2}, {"chat_alias": "fast"}])
async def test_answer_options_without_e2e_mode_are_refused(tmp_path, options):
    with pytest.raises(EvalRunError, match="e2e"):
        await execute_run(
            make_env(),
            load_dataset("tiny", split="test"),
            parse_run_config(CONFIG),
            cache_dir=tmp_path,
            **options,
        )


async def test_a_dataset_without_expected_answers_cannot_run_e2e(tmp_path):
    dataset = load_dataset("tiny", split="test")
    bare = LoadedDataset(
        spec=dataset.spec,
        split=dataset.split,
        sha256=dataset.sha256,
        corpus=dataset.corpus,
        queries=[
            EvalQuery(q.query_id, q.text, q.asker, q.qrels, q.hidden_doc_ids, q.tags)
            for q in dataset.queries
        ],
        lifecycle=dataset.lifecycle,
    )

    with pytest.raises(EvalRunError, match="expected answers"):
        await execute_run(
            make_env(scripted({})),
            bare,
            parse_run_config(CONFIG),
            cache_dir=tmp_path,
            mode="e2e",
        )


async def test_a_failing_chat_model_aborts_the_run_instead_of_counting_a_miss(tmp_path):
    chat = ServedChat(fail_with=RuntimeError("upstream down"), headers=chat_headers("smart"))

    with pytest.raises(Exception, match="model call|upstream"):
        await e2e_tiny(tmp_path, chat)


# --------------------------------------------------------------------------------------- CLI


@pytest.fixture
def env_file(tmp_path):
    path = tmp_path / ".env.eval"
    path.write_text("EMBEDDING_ALIAS=embed\n", encoding="utf-8")
    return path


def provider_with(chat: ServedChat) -> FakeModelProvider:
    return FakeModelProvider(chat={"smart": chat}, embeddings=served_provider()[1])


def cli_run(tmp_path, env_file, provider, *extra):
    return cli.main(
        [
            "--env-file",
            str(env_file),
            "--cache-dir",
            str(tmp_path / "cache"),
            "run",
            "--dataset",
            "tiny",
            "--config",
            str(ROOT / "benchmarks" / "configs" / "baseline_dense.yaml"),
            *extra,
        ],
        model_provider=provider,
    )


def test_the_cli_runs_e2e_and_prints_the_answer_summary(tmp_path, env_file, capsys):
    provider = provider_with(scripted({}))

    code = cli_run(tmp_path, env_file, provider, "--e2e", "--repeats", "2", "--limit", "4")

    out = capsys.readouterr().out
    assert code == 0, out
    assert "answers: correct=" in out and "all_n_correct_rate=" in out and "leak_count=0" in out
    directory = Path(out.split("run written: ")[1].splitlines()[0])
    loaded = load_run(directory)
    assert loaded.manifest.kind == "e2e" and loaded.manifest.repeats == 2
    assert all(len(item.e2e) == 2 for item in loaded.items) and len(loaded.items) == 4


def test_the_cli_refuses_answer_options_without_e2e(tmp_path, env_file, capsys):
    with pytest.raises(SystemExit) as stop:
        cli_run(tmp_path, env_file, provider_with(scripted({})), "--repeats", "2")

    assert stop.value.code == 2
    assert "e2e" in capsys.readouterr().err


def test_the_cli_refuses_to_freeze_an_e2e_run_without_the_text_flag(tmp_path, env_file, capsys):
    assert cli_run(tmp_path, env_file, provider_with(scripted({})), "--e2e") == 0
    run_dir = Path(capsys.readouterr().out.split("run written: ")[1].splitlines()[0])
    baselines = tmp_path / "baselines"
    base = ["--env-file", str(env_file), "freeze", str(run_dir), "--baselines-dir", str(baselines)]

    with pytest.raises(SystemExit) as stop:
        cli.main([*base, "--name", "e2e-a"])
    assert stop.value.code == 2 and not baselines.exists()
    assert cli.main([*base, "--name", "e2e-b", "--include-answer-text"]) == 0
