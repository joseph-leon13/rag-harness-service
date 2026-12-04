"""Persistence and ingestion settings: every validator branch added in phase 2."""

from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from rag_harness_service.core.config import (
    CheckpointerKind,
    Settings,
    StorageBackend,
    secrets_dir_from_env,
)
from tests.fakes import make_settings

URL = "postgresql://rag_app@db:5432/rag"
PROD_SECRET = "p" * 8 + "Zk9-unit-test-secret-value-0123456789"


def build(**values):
    return make_settings(**values)


def test_defaults_are_in_memory_and_valid():
    settings = build()
    assert settings.storage_backend is StorageBackend.MEMORY
    assert settings.checkpointer is CheckpointerKind.MEMORY
    assert settings.database_url is None
    assert settings.allow_ephemeral_storage is False


@pytest.mark.parametrize("field", ["storage_backend", "checkpointer"])
def test_postgres_requires_a_database_url(field):
    with pytest.raises(ValidationError, match="requires DATABASE_URL"):
        build(**{field: "postgres"})


@pytest.mark.parametrize("field", ["storage_backend", "checkpointer"])
def test_either_postgres_selector_accepts_a_valid_url(field):
    assert build(**{field: "postgres", "database_url": URL}).database_url == URL


@pytest.mark.parametrize(
    "url", ["mysql://u@h/db", "http://h/db", "sqlite:///x.db", "h:5432/db", "not a url"]
)
def test_database_url_must_be_postgresql(url):
    with pytest.raises(ValidationError, match="postgresql"):
        build(storage_backend="postgres", database_url=url)


@pytest.mark.parametrize("scheme", ["postgresql", "postgres"])
def test_both_postgres_url_schemes_are_accepted(scheme):
    build(storage_backend="postgres", database_url=f"{scheme}://u@h:5432/db")


def test_password_in_url_and_in_setting_is_refused():
    with pytest.raises(ValidationError, match="not both"):
        build(
            storage_backend="postgres",
            database_url="postgresql://u:pw@h/db",
            database_password="other",
        )


def test_password_in_url_is_allowed_in_development():
    build(storage_backend="postgres", database_url="postgresql://u:pw@h/db")


@pytest.mark.parametrize("environment", ["staging", "production"])
def test_password_in_url_is_refused_outside_development(environment):
    with pytest.raises(ValidationError, match="DATABASE_PASSWORD"):
        build(
            environment=environment,
            jwt_secret=PROD_SECRET,
            storage_backend="postgres",
            checkpointer="postgres",
            database_url="postgresql://u:pw@h/db",
        )


QUERY_PASSWORD_URLS = [
    "postgresql://u@h/db?password=pw",
    "postgresql://u@h/db?sslmode=require&password=pw",
    "postgresql://u@h/db?password=pw&sslmode=require",
    "postgresql://u@h/db?PASSWORD=pw",
    "postgresql://u@h/db?%70assword=pw",  # libpq percent-decodes parameter names
    "postgresql://u@h/db?pass%77ord=pw",
    "postgres://u@h:5432/db?application_name=x&password=p%40ss",
    "postgresql://u:@h/db?password=pw",  # an empty userinfo password does not hide the query one
    "postgresql://u@h1:1,h2:2/db?password=pw",
]
HARMLESS_URLS = [
    "postgresql://u@h/db",
    "postgresql://u@h/db?sslmode=require",
    "postgresql://u@h/db?password=",  # blank: libpq treats it as no password
    "postgresql://u@h/db?passfile=/run/secrets/pgpass",  # a file path, not a password
    "postgresql://u@h/db?options=-c%20search_path%3Drag",
    "postgresql://u:@h/db",
]


@pytest.mark.parametrize("environment", ["staging", "production"])
@pytest.mark.parametrize("url", QUERY_PASSWORD_URLS)
def test_a_password_query_parameter_is_refused_outside_development(environment, url):
    with pytest.raises(ValidationError, match="DATABASE_PASSWORD"):
        build(
            environment=environment,
            jwt_secret=PROD_SECRET,
            storage_backend="postgres",
            checkpointer="postgres",
            database_url=url,
        )


@pytest.mark.parametrize("url", QUERY_PASSWORD_URLS)
def test_a_password_query_parameter_and_database_password_together_are_refused(url):
    with pytest.raises(ValidationError, match="not both"):
        build(storage_backend="postgres", database_url=url, database_password="other")


@pytest.mark.parametrize("url", QUERY_PASSWORD_URLS)
def test_a_password_query_parameter_is_still_allowed_in_development(url):
    assert build(storage_backend="postgres", database_url=url).database_url == url


@pytest.mark.parametrize("url", HARMLESS_URLS)
def test_urls_without_a_password_pass_in_production_with_the_setting(url):
    settings = build(
        environment="production",
        jwt_secret=PROD_SECRET,
        storage_backend="postgres",
        checkpointer="postgres",
        database_url=url,
        database_password="s3cret-value",
    )
    assert settings.database_url == url


def test_password_from_setting_is_accepted_in_production_and_stays_secret():
    settings = build(
        environment="production",
        jwt_secret=PROD_SECRET,
        storage_backend="postgres",
        checkpointer="postgres",
        database_url=URL,
        database_password="s3cret-value",
    )
    assert isinstance(settings.database_password, SecretStr)
    assert "s3cret-value" not in repr(settings)


def test_production_refuses_memory_storage_by_default():
    with pytest.raises(ValidationError, match="ALLOW_EPHEMERAL_STORAGE"):
        build(environment="production", jwt_secret=PROD_SECRET)


def test_production_refuses_when_only_the_checkpointer_is_memory():
    with pytest.raises(ValidationError, match="in-memory storage"):
        build(
            environment="production",
            jwt_secret=PROD_SECRET,
            storage_backend="postgres",
            database_url=URL,
        )


def test_production_accepts_memory_when_explicitly_ephemeral():
    build(environment="production", jwt_secret=PROD_SECRET, allow_ephemeral_storage=True)


def test_production_accepts_full_postgres_without_the_ephemeral_flag():
    build(
        environment="production",
        jwt_secret=PROD_SECRET,
        storage_backend="postgres",
        checkpointer="postgres",
        database_url=URL,
    )


def test_staging_does_not_refuse_memory_storage():
    build(environment="staging", jwt_secret=PROD_SECRET)


def test_pool_min_above_max_is_refused():
    with pytest.raises(ValidationError, match="pool min size"):
        build(db_pool_min_size=5, db_pool_max_size=4)


def test_checkpoint_pool_min_above_max_is_refused():
    with pytest.raises(ValidationError, match="pool min size"):
        build(checkpoint_pool_min_size=5, checkpoint_pool_max_size=4)


def test_equal_pool_sizes_are_accepted():
    build(db_pool_min_size=3, db_pool_max_size=3)


def test_lease_must_be_at_least_three_heartbeats():
    with pytest.raises(ValidationError, match="3x"):
        build(ingest_job_lease_seconds=60, ingest_heartbeat_seconds=30)


def test_lease_of_exactly_three_heartbeats_is_accepted():
    build(ingest_job_lease_seconds=90, ingest_heartbeat_seconds=30)


@pytest.mark.parametrize(
    "overrides",
    [
        {"db_pool_min_size": -1},
        {"db_pool_max_size": 0},
        {"db_pool_max_size": 101},
        {"db_pool_timeout_seconds": 0},
        {"db_statement_timeout_ms": -1},
        {"ingest_max_active_jobs_per_tenant": 0},
        {"ingest_max_concurrent_jobs": 0},
        {"ingest_job_lease_seconds": 29},
        {"ingest_heartbeat_seconds": 0.5},
    ],
)
def test_out_of_range_values_are_refused(overrides):
    with pytest.raises(ValidationError):
        build(**overrides)


def test_postgres_dsn_is_gone():
    assert "postgres_dsn" not in Settings.model_fields


def test_database_password_is_read_from_a_secrets_file(tmp_path: Path):
    (tmp_path / "database_password").write_text("from-file\n")

    settings = Settings(_env_file=None, _secrets_dir=str(tmp_path))

    assert settings.database_password is not None
    assert settings.database_password.get_secret_value() == "from-file"


def test_secrets_dir_comes_from_rag_secrets_dir(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("RAG_SECRETS_DIR", raising=False)
    assert secrets_dir_from_env() is None
    monkeypatch.setenv("RAG_SECRETS_DIR", "")
    assert secrets_dir_from_env() is None
    monkeypatch.setenv("RAG_SECRETS_DIR", "/run/secrets")
    assert secrets_dir_from_env() == "/run/secrets"


def test_make_settings_is_hermetic_against_the_ambient_secrets_dir():
    # make_settings pins an empty secrets directory, so real secrets never leak into tests.
    assert make_settings().database_password is None
