"""Eval dataset model, run schemas, chunking contracts and the repository factory (Phase 0a)."""

import subprocess
import sys
from datetime import UTC, date, datetime

import pytest
from pydantic import ValidationError

from rag_harness_service.core.config import Settings
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.evals import cli
from rag_harness_service.evals.datasets.model import (
    Asker,
    CorpusDoc,
    DatasetSpec,
    EvalQuery,
    ExpectedAnswer,
    LifecycleEvent,
)
from rag_harness_service.evals.schemas import (
    K_VALUES,
    DatasetRef,
    DecisionRules,
    EnvironmentInfo,
    ItemResult,
    RunManifest,
    ServedModel,
)
from rag_harness_service.pipelines.ingestion.contracts import ChunkDraft, ChunkPlan
from rag_harness_service.repositories.factory import Repositories, build_repositories
from rag_harness_service.repositories.memory import InMemoryVectorRepository
from tests.fakes import make_settings

SPEC = dict(
    name="scifact",
    version="1",
    kind="beir",
    source_url=None,
    md5=None,
    license="CC BY-NC 2.0",
    default_profile="default",
    splits=("train", "test"),
    decision_split="test",
    tuning_split="train",
)


# ---------------------------------------------------------------------------------- dataset model


@pytest.mark.parametrize("name", ["s", "Sci", "1sci", "a" * 17, "sci_fact", "sci fact", ""])
def test_a_dataset_name_must_fit_the_eval_tenant_id(name):
    with pytest.raises(ValueError, match="dataset name"):
        DatasetSpec(**{**SPEC, "name": name})


@pytest.mark.parametrize("name", ["nfcorpus", "synthetic-tech", "ab", "a" * 16])
def test_valid_dataset_names(name):
    assert DatasetSpec(**{**SPEC, "name": name}).name == name


@pytest.mark.parametrize("doc_id", ["", "has space", "a/b", "x" * 129, "ünï"])
def test_a_corpus_doc_id_must_match_the_document_id_pattern(doc_id):
    with pytest.raises(ValueError, match="doc_id"):
        CorpusDoc(doc_id=doc_id, title="t", text="x")


@pytest.mark.parametrize("key", ["", "Main", "a-b", "x" * 9, "a b"])
def test_a_tenant_key_is_short_lowercase_alphanumeric(key):
    with pytest.raises(ValueError, match="tenant_key"):
        CorpusDoc(doc_id="d", title="t", text="x", tenant_key=key)
    with pytest.raises(ValueError, match="tenant_key"):
        Asker(tenant_key=key)


def test_defaults_match_the_documented_eval_actors():
    doc = CorpusDoc(doc_id="d1", title="t", text="x")
    query = EvalQuery(query_id="q1", text="what")

    assert (doc.tenant_key, doc.classification, doc.owner) == (
        "main",
        Classification.PUBLIC,
        "eval-ingest",
    )
    assert query.asker == Asker("main", Classification.PUBLIC, "eval-asker")
    assert query.qrels == {} and query.hidden_doc_ids == frozenset() and query.expected is None


def test_query_defaults_are_not_shared_between_instances():
    first, second = EvalQuery("a", "x"), EvalQuery("b", "y")

    assert first.qrels is not second.qrels
    assert ExpectedAnswer(kind="refusal").values == ()


def test_a_lifecycle_event_is_consistent_with_its_action():
    LifecycleEvent(1, "reclassify", "a", "d1", Classification.RESTRICTED)
    LifecycleEvent(2, "delete", "a", "d1")
    with pytest.raises(ValueError, match="classification"):
        LifecycleEvent(1, "reclassify", "a", "d1")
    with pytest.raises(ValueError, match="no classification"):
        LifecycleEvent(2, "delete", "a", "d1", Classification.PUBLIC)


# ------------------------------------------------------------------------------------ run schemas

DATASET_REF = dict(
    name="scifact", version="1", split="test", sha256="0" * 64, license="x", n_docs=1, n_queries=1
)
ENVIRONMENT = dict(
    backend="memory",
    package_version="0.1.0",
    git_sha=None,
    git_dirty=None,
    python="3.12",
    platform="linux",
    database=None,
    embedding_endpoint=None,
)


SERVED = ServedModel(alias="embed", model_id="embed-local-1", model_name="openai/bge-m3")


def manifest(**environment) -> RunManifest:
    return RunManifest(
        run_id="r1",
        created_at=datetime.now(UTC),
        kind="retrieval",
        dataset=DatasetRef(**DATASET_REF),
        config_hash="h",
        index_fingerprint="i",
        config={},
        environment=EnvironmentInfo(**{**ENVIRONMENT, **environment}),
        served_models=[SERVED],
        depth_chunks=200,
        depth_docs=100,
        seed=7,
    )


@pytest.mark.parametrize(
    "database",
    [
        "postgresql://user:secret@host:5432/rag_eval",
        "user:secret@host:5432/rag_eval",
        "host:5432/rag_eval?password=secret",
        "host:5432/rag_eval?sslmode=require",
        "host:5432",
        "host:5432/db/extra",
        "",
        "host db",
    ],
)
def test_a_database_location_that_could_carry_credentials_is_refused(database):
    with pytest.raises(ValidationError, match="database"):
        manifest(database=database)


@pytest.mark.parametrize("database", [None, "127.0.0.1:55432/rag_eval", "db.internal/rag_eval"])
def test_a_plain_database_location_is_accepted(database):
    assert manifest(database=database).environment.database == database


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://user:pw@127.0.0.1:8081",
        "http://127.0.0.1:8081/v1",
        "http://127.0.0.1:8081?key=secret",
        "127.0.0.1:8081",
        "ftp://host",
    ],
)
def test_an_embedding_endpoint_is_an_origin_only(endpoint):
    with pytest.raises(ValidationError, match="embedding_endpoint"):
        manifest(embedding_endpoint=endpoint)
    assert (
        manifest(embedding_endpoint="http://127.0.0.1:8081").environment.embedding_endpoint
        == "http://127.0.0.1:8081"
    )


def test_run_models_forbid_unknown_fields_and_are_frozen():
    with pytest.raises(ValidationError):
        DatasetRef(**DATASET_REF, surprise=1)
    ref = DatasetRef(**DATASET_REF)
    with pytest.raises(ValidationError):
        ref.name = "x"


def test_a_manifest_round_trips_through_json():
    original = manifest(database="localhost:5432/rag_eval")

    assert RunManifest.model_validate_json(original.model_dump_json()) == original
    assert original.schema_version == 1 and original.repeats == 1


def test_an_item_with_an_unknown_miss_tag_or_outcome_is_refused():
    base = dict(
        query_id="q",
        tenant_key="main",
        tags=[],
        ranking=[],
        metrics={},
        miss_tags={},
        hidden_leaks=[],
        permission_violations=0,
        query_redacted=False,
        stage_ms={},
        total_ms=1.0,
    )
    ItemResult(**base)
    with pytest.raises(ValidationError):
        ItemResult(**{**base, "miss_tags": {"d1": "not_a_tag"}})
    with pytest.raises(ValidationError):
        ItemResult(
            **{**base, "e2e": [{"outcome": "maybe", "leak": False, "answer": "", "latency_ms": 1}]}
        )


def test_decision_rules_parse_a_registered_rule_set():
    rules = DecisionRules(
        schema_version=1,
        registered=date(2026, 12, 4),
        primary_metric="ndcg@10",
        decision_split="test",
        datasets=["scifact"],
        adopt_macro_mean_delta_min=0.01,
        adopt_pooled_ci_lower_gt=0.0,
        max_single_dataset_drop=0.02,
        hard_zero=["hidden_leaks"],
        bm25_sanity_band={"scifact": (0.615, 0.715)},
        n_resamples=1000,
        confidence=0.95,
        seed=1,
        ci_abs_tolerance=1e-9,
    )

    assert rules.bm25_sanity_band["scifact"] == (0.615, 0.715)
    assert K_VALUES == (1, 3, 5, 10, 100)


# ------------------------------------------------------------- chunk contracts, cli, factory


def test_chunk_contracts_default_to_no_parent_and_no_metadata():
    draft = ChunkDraft(text="x")
    plan = ChunkPlan(chunks=(draft,), parents=())

    assert (draft.parent_id, dict(draft.metadata)) == (None, {})
    assert plan.parents == ()


def test_the_rag_eval_entry_point_requires_a_command():
    with pytest.raises(SystemExit) as refused:
        cli.main([])

    assert refused.value.code == 2


def test_the_repository_factory_builds_the_memory_backend_without_a_database():
    repos = build_repositories(make_settings())

    assert isinstance(repos, Repositories) and repos.database is None
    assert isinstance(repos.vectors, InMemoryVectorRepository)
    assert build_repositories(make_settings()).vectors is not repos.vectors


def test_the_factory_chooses_postgres_only_on_the_postgres_setting():
    settings = make_settings(
        storage_backend="postgres", database_url="postgresql://rag_app@db.invalid:5432/rag"
    )

    repos = build_repositories(settings)

    assert repos.database is not None  # the pool is built unopened; nothing connects here
    assert type(repos.vectors).__name__ == "PostgresVectorRepository"
    assert isinstance(settings, Settings)


@pytest.mark.parametrize(
    "module",
    [
        "rag_harness_service.repositories.factory",
        "rag_harness_service.evals.cli",
        "rag_harness_service.evals.schemas",
        "rag_harness_service.evals.datasets.model",
        "rag_harness_service.retrieval.contracts",
        "rag_harness_service.domain_profile.schema",
        "rag_harness_service.evals.metrics.ranking",
        "rag_harness_service.evals.metrics.stats",
        "rag_harness_service.evals.metrics.checks",
        "rag_harness_service.evals.runs.storage",
        "rag_harness_service.evals.runs.compare",
        "rag_harness_service.evals.datasets.registry",
        "rag_harness_service.evals.datasets.beir",
        "rag_harness_service.evals.datasets.cache",
        "rag_harness_service.evals.datasets.synthetic_loader",
        "rag_harness_service.evals.synthetic.generator",
        "rag_harness_service.evals.synthetic.llm_render",
        "rag_harness_service.evals.environment",
        "rag_harness_service.evals.runner",
        "rag_harness_service.evals.embedding_cache",
        "rag_harness_service.evals.run_config",
        "rag_harness_service.evals.miss_tags",
        "rag_harness_service.pipelines.ingestion.indexing",
    ],
)
def test_the_eval_side_modules_never_import_fastapi_or_the_api_container(module):
    code = (
        f"import sys, {module}; "
        "bad = sorted(m for m in sys.modules if m == 'fastapi' or m.startswith("
        "('rag_harness_service.api', 'rag_harness_service.container'))); "
        "print(bad); sys.exit(1 if bad else 0)"
    )

    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert result.returncode == 0, result.stdout + result.stderr


# --------------------------------------------------------------------------------- project files


def test_pyproject_pins_runtime_dependencies_exactly_and_registers_the_eval_entry_point():
    import tomllib
    from pathlib import Path

    project = tomllib.loads(
        (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(encoding="utf-8")
    )

    dependencies = project["project"]["dependencies"]
    assert all("==" in dep for dep in dependencies), dependencies
    # 3.1.1, not the two-day-old 3.2.1: the analyzer version embeds this version, so a bump
    # forces lexical reindexing and deserves a soak period
    assert "snowballstemmer==3.1.1" in dependencies
    assert project["project"]["scripts"]["rag-eval"] == "rag_harness_service.evals.cli:main"
    markers = project["tool"]["pytest"]["ini_options"]["markers"]
    assert {marker.split(":")[0] for marker in markers} == {
        "postgres",
        "beir",
        "gateway",
        "upstream",
        "observability",
    }


def test_a_manifest_must_name_the_models_that_served_the_run():
    data = manifest().model_dump()
    data["served_models"] = []
    with pytest.raises(ValidationError):
        RunManifest.model_validate(data)
    del data["served_models"]
    with pytest.raises(ValidationError):
        RunManifest.model_validate(data)


def test_served_models_are_sorted_and_never_repeated():
    data = manifest().model_dump()
    smart = {"alias": "smart", "model_id": "smart-local-1", "model_name": "openai/q"}
    embed = SERVED.model_dump()
    data["served_models"] = [smart, embed]
    assert [m.alias for m in RunManifest.model_validate(data).served_models] == ["embed", "smart"]
    data["served_models"] = [embed, embed]
    with pytest.raises(ValidationError):
        RunManifest.model_validate(data)


@pytest.mark.parametrize("bad", ["", "has space", "x" * 201, "tab\there", "caf\u00e9"])
def test_a_served_model_field_is_short_printable_ascii(bad):
    with pytest.raises(ValidationError):
        ServedModel(alias="embed", model_id=bad, model_name="openai/bge-m3")
