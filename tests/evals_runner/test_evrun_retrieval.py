"""Keyword-only and hybrid configs in the benchmark runner: the `retrieval:` section, the index
fingerprint, strict legs, tuning overrides and the BM25 sanity band. Memory backend, fake
embeddings, the committed `tiny` fixture."""

import shutil
from pathlib import Path

import pytest
import yaml

from rag_harness_service.core.exceptions import ConfigurationError
from rag_harness_service.evals import cli
from rag_harness_service.evals import runner as runner_module
from rag_harness_service.evals.datasets.registry import load_dataset
from rag_harness_service.evals.environment import index_fingerprint
from rag_harness_service.evals.run_config import (
    RunConfigError,
    canonical_config,
    digest,
    load_run_config,
    parse_run_config,
)
from rag_harness_service.evals.runner import (
    EvalRunError,
    QueryEvidence,
    execute_run,
    retrieval_counts,
)
from rag_harness_service.evals.runs.compare import bm25_sanity
from rag_harness_service.evals.runs.storage import load_run
from rag_harness_service.retrieval.stages.legs import LexicalLeg
from tests.evalfakes import served_provider
from tests.evals_runner.test_evrun_runner import CONFIG, make_env, run_tiny
from tests.fakes import make_settings

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "benchmarks" / "configs"
BASELINES = ROOT / "benchmarks" / "baselines"
HYBRID = {"retrieval": {"dense": True, "lexical": True}}
LEXICAL = {"retrieval": {"dense": False, "lexical": True}}


# ---------------------------------------------------------------------------------- the config


@pytest.mark.parametrize(
    ("section", "message"),
    [
        ({"lexcial": True}, "unknown retrieval keys"),
        ({"bm25": {"k": 1}}, "unknown retrieval.bm25 keys"),
        ({"lexical": "yes"}, "retrieval.lexical must be true or false"),
        ({"dense": False}, "at least one candidate leg"),
        ({"rrf_k": 0}, "1..1000"),
        ({"rrf_k": 1.5}, "retrieval.rrf_k must be an integer"),
        ({"candidate_k": True}, "retrieval.candidate_k must be an integer"),
        ({"bm25": {"b": 2}}, "b 0..1"),
        ({"bm25": {"k1": "x"}}, "retrieval.bm25.k1 must be a number"),
        ({"profile": ""}, "retrieval.profile must be a non-empty string"),
        ("dense", "retrieval must be a mapping"),
    ],
)
def test_a_bad_retrieval_section_is_refused_naming_the_key(section, message):
    with pytest.raises(RunConfigError, match=message):
        parse_run_config({**CONFIG, "retrieval": section})


def test_the_committed_configs_parse_to_the_documented_legs():
    lexical = load_run_config(CONFIGS / "lexical_only.yaml").retrieval
    hybrid = load_run_config(CONFIGS / "hybrid_rrf.yaml").retrieval
    dense = load_run_config(CONFIGS / "baseline_dense.yaml").retrieval

    assert dense is None
    assert lexical.config.legs == ("lexical",) and hybrid.config.legs == ("dense", "lexical")
    assert (lexical.config.rrf_k, lexical.config.candidate_k) == (60, 50)
    assert (hybrid.config.rrf_k, hybrid.config.candidate_k) == (10, 50)  # frozen after tuning
    for spec in (lexical, hybrid):
        assert (spec.config.bm25_k1, spec.config.bm25_b) == (0.9, 0.4)
        assert spec.profile == "default" and not spec.config.identifier


@pytest.mark.parametrize("name", ["ci-tiny", "dense-scifact", "dense-synthetic-tech"])
def test_a_config_without_a_retrieval_section_keeps_its_canonical_form_and_hash(name):
    """The frozen baselines were recorded before the section existed: their hash must still be
    what `baseline_dense.yaml` produces."""
    frozen = load_run(BASELINES / name).manifest
    chunking = frozen.config["chunking"]
    settings = make_settings(chunk_size=chunking["size"], chunk_overlap=chunking["overlap"])

    canonical = canonical_config(load_run_config(CONFIGS / "baseline_dense.yaml"), settings)

    assert canonical == frozen.config
    assert digest(canonical) == frozen.config_hash
    assert "profile" not in canonical and "overrides" not in canonical


def test_a_retrieval_section_changes_the_hash_and_records_legs_and_parameters():
    settings = make_settings()
    plain = canonical_config(parse_run_config(CONFIG), settings)
    hybrid = canonical_config(parse_run_config({**CONFIG, **HYBRID}), settings)
    tuned = canonical_config(
        parse_run_config({**CONFIG, "retrieval": {**HYBRID["retrieval"], "rrf_k": 20}}), settings
    )

    assert len({digest(plain), digest(hybrid), digest(tuned)}) == 3
    assert hybrid["retrieval"]["mode"] == "dense+lexical"
    assert hybrid["retrieval"]["rrf_k"] == 60 and hybrid["retrieval"]["bm25_k1"] == 0.9


# ----------------------------------------------------------------------------- the overrides


def hybrid_file(tmp_path: Path) -> Path:
    path = tmp_path / "hybrid.yaml"
    path.write_text(yaml.safe_dump({**CONFIG, **HYBRID}), encoding="utf-8")
    return path


def test_set_overrides_the_tuning_knobs_and_records_them(tmp_path):
    config = load_run_config(
        hybrid_file(tmp_path),
        ["retrieval.rrf_k=20", "retrieval.bm25.k1=1.2", "retrieval.bm25.b=0.5"],
    )

    assert (config.retrieval.config.rrf_k, config.retrieval.config.bm25_k1) == (20, 1.2)
    assert config.overrides == {
        "retrieval.bm25.b": 0.5,
        "retrieval.bm25.k1": 1.2,
        "retrieval.rrf_k": 20,
    }
    recorded = canonical_config(config, make_settings())
    assert recorded["overrides"] == config.overrides
    untuned = canonical_config(load_run_config(hybrid_file(tmp_path)), make_settings())
    assert digest(recorded) != digest(untuned)


@pytest.mark.parametrize(
    ("assignment", "message"),
    [
        ("retrieval.lexical=false", "cannot --set"),
        ("retrieval.profile=other", "cannot --set"),
        ("top_k=5", "cannot --set"),
        ("retrieval.rrf_k", "cannot --set"),
        ("retrieval.rrf_k=0", "1..1000"),
        ("retrieval.rrf_k=abc", "must be an integer"),
    ],
)
def test_set_refuses_what_is_not_a_tuning_knob_or_not_valid(tmp_path, assignment, message):
    with pytest.raises(RunConfigError, match=message):
        load_run_config(hybrid_file(tmp_path), [assignment])


def test_set_needs_a_retrieval_section(tmp_path):
    path = tmp_path / "dense.yaml"
    path.write_text(yaml.safe_dump(CONFIG), encoding="utf-8")

    with pytest.raises(RunConfigError, match="needs a run config with a retrieval section"):
        load_run_config(path, ["retrieval.rrf_k=20"])


# ------------------------------------------------------------------------------ the fingerprint


def test_the_fingerprint_changes_with_the_analyzer_and_chunker_version_only_when_given():
    base = dict(
        dataset_sha256="a" * 64,
        embedding_identity="embed",
        served_model_name="fake/a",
        chunk_size=1000,
        chunk_overlap=150,
    )
    profiled = {**base, "analyzer_version": "a1-x", "chunker_version": "c1-x"}

    distinct = {
        index_fingerprint(**base),
        index_fingerprint(**profiled),
        index_fingerprint(**{**profiled, "analyzer_version": "a1-y"}),
        index_fingerprint(**{**profiled, "chunker_version": "c1-y"}),
    }

    assert len(distinct) == 4
    # a legacy index keeps the fingerprint it had before the versions existed
    assert index_fingerprint(**base) == (
        "5a81b7b282d6abab097698a0321f7e22fd1c762db3c44ad6d07d15c592bb1810"
    )


async def test_a_profile_with_another_analyzer_never_reuses_the_index(tmp_path):
    other = tmp_path / "unstemmed.yaml"
    profile = yaml.safe_load(
        (ROOT / "src/rag_harness_service/domain_profile/profiles/default.yaml").read_text("utf-8")
    )
    other.write_text(
        yaml.safe_dump({**profile, "analyzer": {**profile["analyzer"], "stemmer": "none"}}),
        encoding="utf-8",
    )
    env = make_env()
    await env.open()

    stemmed = await run_tiny(tmp_path, config=LEXICAL, env=env)
    unstemmed = await run_tiny(
        tmp_path, config={"retrieval": {**LEXICAL["retrieval"], "profile": str(other)}}, env=env
    )
    again = await run_tiny(tmp_path, config=LEXICAL, env=env)

    assert stemmed.manifest.index_fingerprint != unstemmed.manifest.index_fingerprint
    assert stemmed.manifest.index_fingerprint == again.manifest.index_fingerprint
    assert unstemmed.manifest.config["profile"]["source"] == "unstemmed.yaml"  # no local path
    assert (
        stemmed.manifest.config["profile"]["analyzer_version"]
        != unstemmed.manifest.config["profile"]["analyzer_version"]
    )


# ----------------------------------------------------------------------------------- the runs


async def test_a_lexical_only_run_scores_through_the_keyword_leg(tmp_path):
    data = await run_tiny(tmp_path, config=LEXICAL)

    manifest = data.manifest
    assert manifest.config["retrieval"]["legs"] == ["lexical"]
    assert manifest.config["profile"]["name"] == "default"
    assert manifest.config["profile"]["checksum"] and manifest.config["profile"]["chunker_version"]
    assert data.summary.counts["hidden_leaks"] == 0
    assert data.summary.counts["permission_violations"] == 0
    assert data.summary.metrics["ndcg@10"].mean > 0
    assert any(item.ranking for item in data.items)


async def test_a_hybrid_run_differs_from_dense_and_records_its_configuration(tmp_path):
    dense = await run_tiny(tmp_path)
    hybrid = await run_tiny(tmp_path, config=HYBRID)

    assert hybrid.manifest.config_hash != dense.manifest.config_hash
    assert hybrid.manifest.config["retrieval"]["mode"] == "dense+lexical"
    assert hybrid.manifest.index_fingerprint != dense.manifest.index_fingerprint
    assert hybrid.summary.counts["hidden_leaks"] == 0
    assert hybrid.summary.counts["permission_violations"] == 0
    assert [i.ranking for i in hybrid.items] != [i.ranking for i in dense.items]


async def test_a_degraded_keyword_leg_fails_the_run_instead_of_scoring_dense_only(
    tmp_path, monkeypatch
):
    real = LexicalLeg.generate
    calls = []

    async def flaky(self, request, query, *, limit):
        calls.append(1)
        if len(calls) == 1:  # one query only: the yield check alone would not notice
            raise RuntimeError("keyword index unavailable")
        return await real(self, request, query, limit=limit)

    monkeypatch.setattr(LexicalLeg, "generate", flaky)

    with pytest.raises(RuntimeError, match="keyword index unavailable"):
        await run_tiny(tmp_path, config=HYBRID)


async def test_a_missing_profile_fails_the_run_before_anything_is_written(tmp_path):
    env = make_env()

    with pytest.raises(ConfigurationError, match="cannot be read"):
        await run_tiny(
            tmp_path, env=env, config={"retrieval": {"lexical": True, "profile": "no-such"}}
        )
    assert await env.repos.vectors.list_document_ids("eval-tiny-x-main", after=None, limit=5) == []


async def test_answer_mode_refuses_a_retrieval_section(tmp_path):
    with pytest.raises(EvalRunError, match="retrieval mode only"):
        await execute_run(
            make_env(),
            load_dataset("tiny"),
            parse_run_config({**CONFIG, **HYBRID}),
            cache_dir=tmp_path,
            mode="e2e",
        )


# ------------------------------------------------------------------------------------- the CLI


@pytest.fixture
def env_file(tmp_path):
    path = tmp_path / ".env.eval"
    path.write_text("EMBEDDING_ALIAS=embed\n", encoding="utf-8")
    return path


def cli_args(tmp_path, env_file, *argv):
    return ["--env-file", str(env_file), "--cache-dir", str(tmp_path / "cache"), *argv]


def last_run_dir(tmp_path):
    return next((tmp_path / "runs").rglob("manifest.json")).parent


def cli_run(tmp_path, env_file, config, *extra):
    code = cli.main(
        cli_args(
            tmp_path,
            env_file,
            "run",
            "--dataset",
            "tiny",
            "--config",
            str(config),
            "--runs-dir",
            str(tmp_path / "runs"),
            *extra,
        ),
        model_provider=served_provider()[0],
    )
    assert code == 0
    return load_run(last_run_dir(tmp_path))


def test_cli_set_tunes_a_run_without_editing_the_committed_config(tmp_path, env_file):
    config = tmp_path / "hybrid_rrf.yaml"
    shutil.copy(CONFIGS / "hybrid_rrf.yaml", config)
    before = config.read_text("utf-8")

    data = cli_run(
        tmp_path,
        env_file,
        config,
        "--set",
        "retrieval.rrf_k=20",
        "--set",
        "retrieval.candidate_k=100",
    )

    assert config.read_text("utf-8") == before
    assert data.manifest.config["overrides"] == {
        "retrieval.candidate_k": 100,
        "retrieval.rrf_k": 20,
    }
    assert (
        data.manifest.config["retrieval"]["rrf_k"],
        data.manifest.config["retrieval"]["candidate_k"],
    ) == (20, 100)


def test_cli_refuses_a_set_that_is_not_a_tuning_knob(tmp_path, env_file):
    with pytest.raises(SystemExit) as refusal:
        cli.main(
            cli_args(
                tmp_path,
                env_file,
                "run",
                "--dataset",
                "tiny",
                "--config",
                str(CONFIGS / "hybrid_rrf.yaml"),
                "--set",
                "retrieval.lexical=false",
            ),
            model_provider=served_provider()[0],
        )
    assert refusal.value.code == 2


# -------------------------------------------------------------------------- the sanity band


def band_rules(low: float, high: float):
    rules = cli.load_rules(cli.DEFAULT_RULES)
    return rules.model_copy(update={"bm25_sanity_band": {"tiny": (low, high)}})


async def test_the_sanity_band_passes_inside_fails_outside_and_refuses_a_hybrid_run(tmp_path):
    lexical = await run_tiny(tmp_path, config=LEXICAL)
    hybrid = await run_tiny(tmp_path, config=HYBRID)
    mean = lexical.summary.metrics["ndcg@10"].mean

    inside = bm25_sanity(lexical, band_rules(mean - 0.01, mean + 0.01))
    below = bm25_sanity(lexical, band_rules(mean + 0.01, 1.0))
    no_band = bm25_sanity(lexical, cli.load_rules(cli.DEFAULT_RULES))  # a band for scifact only
    mixed = bm25_sanity(hybrid, band_rules(0.0, 1.0))

    assert (inside.exit_code, inside.failures) == (0, [])
    assert below.exit_code == 1 and "outside the band" in below.failures[0]
    assert no_band.exit_code == 2 and "no sanity band for 'tiny'" in no_band.failures[0]
    assert mixed.exit_code == 2 and "lexical-only" in mixed.failures[0]


def test_cli_sanity_exit_codes(tmp_path, env_file, capsys):
    data = cli_run(tmp_path, env_file, CONFIGS / "lexical_only.yaml")
    rules = tmp_path / "rules.yaml"
    mean = data.summary.metrics["ndcg@10"].mean
    base = yaml.safe_load(cli.DEFAULT_RULES.read_text("utf-8"))
    runs = str(last_run_dir(tmp_path))

    def write(band):
        rules.write_text(yaml.safe_dump({**base, "bm25_sanity_band": {"tiny": band}}), "utf-8")
        return cli.main(["sanity", runs, "--rules", str(rules)])

    assert write([mean - 0.01, mean + 0.01]) == 0
    assert write([mean + 0.01, 1.0]) == 1
    assert "sanity: FAILED" in capsys.readouterr().out


# ------------------------------------------------------- silent legs, partial runs, evidence


async def test_a_leg_that_returns_nothing_for_every_query_fails_the_run(tmp_path, monkeypatch):
    async def empty(self, request, query, *, limit):
        return []

    monkeypatch.setattr(LexicalLeg, "generate", empty)

    with pytest.raises(EvalRunError, match="the lexical leg produced no candidates for any of 9"):
        await run_tiny(tmp_path, config=HYBRID)
    with pytest.raises(EvalRunError, match="the lexical leg produced no candidates"):
        await run_tiny(tmp_path, config=LEXICAL)


async def test_the_per_leg_yield_is_recorded_for_retrieval_runs_only(tmp_path):
    hybrid = await run_tiny(tmp_path, config=HYBRID)
    dense = await run_tiny(tmp_path)

    counts = hybrid.summary.counts
    assert counts["leg_dense_queries_with_candidates"] == 9
    assert 0 < counts["leg_lexical_queries_with_candidates"] <= 9
    assert counts["leg_lexical_candidates"] >= counts["leg_lexical_queries_with_candidates"]
    assert counts["stale_analyzer_chunks"] == 0 and counts["stage_errors"] == 0
    assert not [name for name in dense.summary.counts if name.startswith("leg_")]


def test_the_yield_check_refuses_a_dead_leg_and_a_stale_analyzer_but_accepts_partial_yield():
    config = parse_run_config({**CONFIG, **HYBRID})

    def evidence(dense, lexical, stale=0):
        return QueryEvidence({"dense": dense, "lexical": lexical}, stale, 0)

    partial = retrieval_counts(config, [evidence(5, 0), evidence(5, 3)])
    assert (
        partial["leg_lexical_queries_with_candidates"] == 1
        and partial["leg_lexical_candidates"] == 3
    )
    with pytest.raises(EvalRunError, match="the lexical leg produced no candidates"):
        retrieval_counts(config, [evidence(5, 0), evidence(5, 0)])
    with pytest.raises(EvalRunError, match="another analyzer version"):
        retrieval_counts(config, [evidence(5, 2, stale=4)])
    assert retrieval_counts(parse_run_config(CONFIG), [evidence(5, 0)]) == {}


async def test_the_limit_is_recorded_only_when_given(tmp_path):
    full = await run_tiny(tmp_path, config=LEXICAL)
    limited = await run_tiny(tmp_path, config=LEXICAL, limit=2)

    assert "limit" not in full.manifest.config and limited.manifest.config["limit"] == 2
    assert full.manifest.config_hash != limited.manifest.config_hash


async def test_overrides_on_the_decision_split_are_flagged_and_others_are_not(tmp_path):
    section = {"retrieval": {**HYBRID["retrieval"], "rrf_k": 20}}
    overrides = {"retrieval.rrf_k": 20}
    config = parse_run_config({**CONFIG, **section}, overrides=overrides)
    untuned = parse_run_config({**CONFIG, **section})

    def run(split, cfg):
        return execute_run(make_env(), load_dataset("tiny", split=split), cfg, cache_dir=tmp_path)

    assert (await run("test", config)).manifest.config["overrides_on_decision_split"] is True
    assert "overrides_on_decision_split" not in (await run("tune", config)).manifest.config
    assert "overrides_on_decision_split" not in (await run("test", untuned)).manifest.config


async def test_each_documents_media_type_reaches_indexing_only_for_profile_runs(
    tmp_path, monkeypatch
):
    seen = []
    real = runner_module.index_document

    async def spy(**kwargs):
        seen.append((kwargs["doc_id"], kwargs.get("media_type"), kwargs.get("profile")))
        return await real(**kwargs)

    monkeypatch.setattr(runner_module, "index_document", spy)
    dataset = load_dataset("tiny")
    types = {doc.doc_id: doc.media_type for doc in dataset.corpus}
    assert "text/csv" in types.values()

    await run_tiny(tmp_path, config={"retrieval": {**LEXICAL["retrieval"], "profile": "tech_docs"}})
    profiled, seen[:] = list(seen), []
    await run_tiny(tmp_path)

    assert {doc_id: media for doc_id, media, _ in profiled} == types
    assert all(profile is not None for *_, profile in profiled)
    assert all(media is None and profile is None for _, media, profile in seen)


# ------------------------------------------------------------------- sanity-band refusals


async def test_the_sanity_band_refuses_a_limited_run_and_a_run_off_the_decision_split(tmp_path):
    limited = await run_tiny(tmp_path, config=LEXICAL, limit=3)
    tuning = await run_tiny(tmp_path, config=LEXICAL, split="tune")
    rules = band_rules(0.0, 1.0)

    refused_limit = bm25_sanity(limited, rules)
    refused_split = bm25_sanity(tuning, rules)

    assert refused_limit.exit_code == 2 and "limited run" in refused_limit.failures[0]
    assert refused_split.exit_code == 2 and "'test' split" in refused_split.failures[0]


async def test_the_sanity_band_is_inclusive_at_both_edges(tmp_path):
    data = await run_tiny(tmp_path, config=LEXICAL)
    mean = data.summary.metrics["ndcg@10"].mean

    assert bm25_sanity(data, band_rules(mean, 1.0)).exit_code == 0  # mean == low
    assert bm25_sanity(data, band_rules(0.0, mean)).exit_code == 0  # mean == high
    assert bm25_sanity(data, band_rules(mean + 1e-9, 1.0)).exit_code == 1
    assert bm25_sanity(data, band_rules(0.0, mean - 1e-9)).exit_code == 1
