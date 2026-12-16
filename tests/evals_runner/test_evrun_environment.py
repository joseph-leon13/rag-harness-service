"""The eval environment: guards, tenant ids, the shared provider constructor, source scans."""

import re
from pathlib import Path

import pytest

from rag_harness_service.core.security.identity import TENANT_ID_RE
from rag_harness_service.evals.environment import (
    EvalEnvironmentError,
    build_environment,
    check_database_guard,
    environment_info,
    eval_tenant_id,
    index_fingerprint,
    load_settings,
)
from rag_harness_service.gateway.client import GatewayModelProvider
from tests.evalfakes import served_provider
from tests.fakes import make_settings

SRC = Path(__file__).resolve().parents[2] / "src" / "rag_harness_service"
FINGERPRINT = "0123456789abcdef" * 4


def postgres_settings(database: str):
    return make_settings(
        storage_backend="postgres", database_url=f"postgresql://rag_app@db.invalid:5432/{database}"
    )


@pytest.mark.parametrize("database", ["rag", "rag_test", "rag_eval_backup", "eval", ""])
def test_the_guard_refuses_a_database_that_is_not_an_eval_database(database):
    with pytest.raises(EvalEnvironmentError, match="_eval"):
        check_database_guard(postgres_settings(database))


def test_the_guard_accepts_an_eval_database_and_ignores_the_memory_backend():
    check_database_guard(postgres_settings("rag_eval"))
    check_database_guard(make_settings())  # memory: no database at all


def test_the_guard_never_echoes_a_password(tmp_path):
    env_file = tmp_path / ".env.eval"
    env_file.write_text(
        "STORAGE_BACKEND=postgres\nDATABASE_URL=postgresql://rag_app@h:5432/rag\n"
        "DATABASE_PASSWORD=hunter2-secret\n",
        encoding="utf-8",
    )

    with pytest.raises(EvalEnvironmentError) as caught:
        load_settings(env_file, "postgres")

    assert "hunter2-secret" not in str(caught.value) and "'rag'" in str(caught.value)


def test_building_the_environment_applies_the_guard_to_injected_settings_too():
    with pytest.raises(EvalEnvironmentError, match="_eval"):
        build_environment(
            settings=postgres_settings("rag"),
            backend="postgres",
            model_provider=served_provider()[0],
        )


def test_a_missing_env_file_is_refused_with_the_names_to_set(tmp_path):
    with pytest.raises(EvalEnvironmentError, match="GATEWAY_API_KEY"):
        load_settings(tmp_path / "absent.env", "memory")


def test_an_invalid_env_file_names_the_field_and_not_the_value(tmp_path):
    env_file = tmp_path / ".env.eval"
    env_file.write_text(
        "GATEWAY_BASE_URL=http://gateway:4000/v1\nCHUNK_SIZE=50\nJWT_SECRET=topsecretvalue\n",
        encoding="utf-8",
    )

    with pytest.raises(EvalEnvironmentError) as caught:
        load_settings(env_file, "memory")

    assert "chunk_size" in str(caught.value).lower() or "GATEWAY" in str(caught.value)
    assert "topsecretvalue" not in str(caught.value)


def test_the_env_file_builds_settings_and_the_backend_flag_wins(tmp_path):
    env_file = tmp_path / ".env.eval"
    env_file.write_text("EMBEDDING_ALIAS=embed-eval\nSTORAGE_BACKEND=postgres\n", encoding="utf-8")

    settings = load_settings(env_file, "memory")

    assert settings.embedding_alias == "embed-eval"
    assert settings.storage_backend.value == "memory"


def test_the_real_provider_is_built_with_the_service_constructor(tmp_path):
    env_file = tmp_path / ".env.eval"
    env_file.write_text(
        "GATEWAY_BASE_URL=http://gateway:4000/v1\nGATEWAY_API_KEY=sk-eval-scoped\n",
        encoding="utf-8",
    )

    env = build_environment(env_file)

    assert isinstance(env.models, GatewayModelProvider)
    assert env.repos.database is None and env.backend == "memory"


def test_without_a_gateway_pair_the_real_provider_refuses_to_be_built(tmp_path):
    env_file = tmp_path / ".env.eval"
    env_file.write_text("EMBEDDING_ALIAS=embed\n", encoding="utf-8")

    with pytest.raises(Exception, match="GATEWAY"):
        build_environment(env_file)


def test_an_injected_provider_replaces_the_real_one_and_nothing_else():
    provider, _ = served_provider()

    env = build_environment(settings=make_settings(), model_provider=provider)

    assert env.models is provider and env.repos.database is None


@pytest.mark.parametrize("dataset", ["tiny", "scifact", "synthetic-tech", "a" * 16])
@pytest.mark.parametrize("tenant_key", ["main", "alpha", "x" * 8])
def test_a_tenant_id_is_prefixed_short_and_valid(dataset, tenant_key):
    tenant_id = eval_tenant_id(dataset, FINGERPRINT, tenant_key)

    assert tenant_id == f"eval-{dataset}-{FINGERPRINT[:12]}-{tenant_key}"
    assert len(tenant_id) <= 64 and TENANT_ID_RE.fullmatch(tenant_id)


@pytest.mark.parametrize("bad", ["", "a b", "x" * 64, "a:b", "A", "x" * 9])
def test_an_invalid_tenant_key_is_refused(bad):
    with pytest.raises(EvalEnvironmentError):
        eval_tenant_id("tiny", FINGERPRINT, bad)


def test_the_index_fingerprint_moves_with_each_input():
    base = dict(
        dataset_sha256="a" * 64,
        embedding_identity="embed",
        served_model_name="fake/a",
        chunk_size=1000,
        chunk_overlap=150,
    )

    fingerprints = {
        index_fingerprint(**base),
        index_fingerprint(**{**base, "dataset_sha256": "b" * 64}),
        index_fingerprint(**{**base, "embedding_identity": "embed|dim=3"}),
        index_fingerprint(**{**base, "chunk_size": 900}),
        index_fingerprint(**{**base, "chunk_overlap": 100}),
        index_fingerprint(**{**base, "served_model_name": "fake/b"}),
    }

    assert len(fingerprints) == 6 and index_fingerprint(**base) == index_fingerprint(**base)


def test_the_environment_block_holds_locations_only():
    settings = make_settings(
        storage_backend="postgres",
        database_url="postgresql://rag_app:pw-in-url@db.internal:5432/rag_eval",
        gateway_base_url="http://gateway:4000/v1",
        gateway_api_key="sk-secret",
    )

    info = environment_info(settings, "postgres")

    assert info.database == "db.internal:5432/rag_eval"
    assert info.embedding_endpoint == "http://gateway:4000"
    assert "pw-in-url" not in info.model_dump_json() and "sk-secret" not in info.model_dump_json()


def test_list_document_ids_is_called_only_by_the_eval_package():
    callers = sorted(
        str(path.relative_to(SRC))
        for path in SRC.rglob("*.py")
        if "repositories" not in path.parts  # the repositories define it; nobody else may call it
        and re.search(r"\.list_document_ids\(", path.read_text(encoding="utf-8"))
    )

    assert callers == ["evals/runner.py"]


@pytest.mark.parametrize(
    "url",
    [
        "postgresql://rag_app@db.invalid:5432/rag_eval?dbname=rag",
        "postgresql://rag_app@db.invalid:5432/rag_eval?sslmode=require&dbname=rag",
        "postgresql://rag_app@db.invalid:5432/rag_eval?service=prod",
        "postgresql://rag_app@db.invalid:5432/rag_eval?host=other&port=1",
        "postgresql://rag_app@db.invalid:5432/rag_eval?DBNAME=rag",
        "postgresql://rag_app@db.invalid:5432/rag_eval?password=x",
        "postgresql://rag_app@db.invalid:5432/?dbname=rag_eval",
    ],
)
def test_a_url_query_that_could_name_another_database_is_refused(url):
    with pytest.raises(EvalEnvironmentError, match="query parameters"):
        check_database_guard(make_settings(storage_backend="postgres", database_url=url))


@pytest.mark.parametrize(
    "query", ["", "?sslmode=require", "?sslmode=verify-full&connect_timeout=5"]
)
def test_only_sslmode_and_connect_timeout_may_follow_the_database_name(query):
    check_database_guard(
        make_settings(
            storage_backend="postgres",
            database_url=f"postgresql://rag_app@db.invalid:5432/rag_eval{query}",
        )
    )
