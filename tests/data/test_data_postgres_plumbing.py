"""Postgres plumbing without a database: conninfo, tenant guard, scan gate, compose, secrets."""

import importlib.util
import re
import stat
from pathlib import Path

import pytest
import yaml
from pydantic import SecretStr

from rag_harness_service.core.exceptions import ConfigurationError
from rag_harness_service.repositories.postgres.database import (
    PostgresDatabase,
    build_conninfo,
)
from tests.fakes import make_settings
from tests.pgtest import PROJECT_ROOT, PgTestSettings, assert_safe_test_url

SRC = PROJECT_ROOT / "src" / "rag_harness_service"
GLOBAL_TX_ALLOWED = {
    SRC / "repositories" / "postgres" / name
    for name in ("database.py", "flags.py", "jobs.py", "startup.py")
}


def test_global_tx_is_referenced_only_by_the_allowlisted_modules() -> None:
    offenders = [
        path.relative_to(PROJECT_ROOT).as_posix()
        for path in sorted(SRC.rglob("*.py"))
        if "global_tx" in path.read_text(encoding="utf-8") and path not in GLOBAL_TX_ALLOWED
    ]
    assert offenders == [], "global_tx bypasses tenant isolation; allowlist it deliberately"


def test_build_conninfo_merges_the_password_and_params() -> None:
    conninfo = build_conninfo(
        "postgresql://rag_app@db:5432/rag", SecretStr("p w"), connect_timeout="3"
    )
    assert "password='p w'" in conninfo and "user=rag_app" in conninfo and "host=db" in conninfo
    assert "connect_timeout=3" in conninfo
    assert "password" not in build_conninfo("postgresql://rag_app@db:5432/rag")


def test_from_settings_requires_a_database_url() -> None:
    with pytest.raises(ConfigurationError, match="DATABASE_URL"):
        PostgresDatabase.from_settings(make_settings())


def test_from_settings_builds_from_url_and_password() -> None:
    settings = make_settings(
        database_url="postgresql://rag_app@db:5432/rag", database_password="s3cret"
    )
    db = PostgresDatabase.from_settings(settings)
    assert "s3cret" not in repr(settings.database_password)
    assert "password=s3cret" in db._conninfo


async def test_pool_is_unavailable_until_opened() -> None:
    db = PostgresDatabase("host=127.0.0.1")
    with pytest.raises(RuntimeError, match="not open"):
        _ = db.pool
    with pytest.raises(RuntimeError, match="not open"):
        async with db.global_tx():
            pass
    await db.close()  # closing a never-opened database is a no-op


@pytest.mark.parametrize(
    "tenant", ["", "a:b", "-lead", "has space", "x" * 65, "t'; DROP TABLE rag.documents;--"]
)
async def test_tenant_tx_rejects_invalid_tenant_ids_before_touching_the_pool(tenant: str) -> None:
    db = PostgresDatabase("host=127.0.0.1")
    with pytest.raises(ValueError, match="invalid tenant_id"):
        async with db.tenant_tx(tenant):
            pass


async def test_open_against_an_unreachable_server_fails_loud_and_leaves_it_closed() -> None:
    db = PostgresDatabase(
        "host=127.0.0.1 port=1 connect_timeout=1 user=x dbname=x", timeout_s=1.5, max_size=1
    )
    with pytest.raises(ConfigurationError, match="could not connect"):
        await db.open()
    with pytest.raises(RuntimeError, match="not open"):
        _ = db.pool


async def test_ping_on_a_closed_database_is_false() -> None:
    assert await PostgresDatabase("host=127.0.0.1").ping() is False


@pytest.mark.parametrize(
    "url",
    [
        "postgresql://u:p@db.example.com:5432/rag_test",
        "postgresql://u:p@127.0.0.1:55432/rag",
        "postgresql://u:p@127.0.0.1:55432/",
    ],
)
def test_destructive_test_guard_refuses_remote_or_non_test_databases(url: str) -> None:
    with pytest.raises(RuntimeError, match="refusing destructive"):
        assert_safe_test_url(url)


def test_destructive_test_guard_accepts_the_local_test_database() -> None:
    assert_safe_test_url("postgresql://u:p@127.0.0.1:55432/rag_test")
    assert_safe_test_url("postgresql://u:p@localhost:55432/rag_test")


def test_pg_test_settings_read_the_prefixed_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_TEST_DATABASE_URL", "postgresql://a@127.0.0.1/x_test")
    monkeypatch.setenv("RAG_TEST_ADMIN_DATABASE_URL", "")
    settings = PgTestSettings()
    assert settings.database_url == "postgresql://a@127.0.0.1/x_test"
    assert settings.admin_database_url is None or settings.admin_database_url.startswith("postgres")


def test_compose_publishes_only_on_loopback_and_pins_the_image_digest() -> None:
    compose = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert compose["name"] == "rag-harness"
    assert re.search(r"@sha256:[0-9a-f]{64}$", compose["services"]["db"]["image"])
    for name, service in compose["services"].items():
        for port in service.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), f"{name} publishes {port} off loopback"
    assert compose["services"]["db"]["ports"] == ["127.0.0.1:55432:5432"]
    for secret in compose["secrets"].values():
        assert secret["file"].startswith("./secrets/")


def test_secrets_and_env_files_are_gitignored() -> None:
    patterns = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    for required in ("secrets/", "compose.env", ".env.*"):
        assert required in patterns


def _load_make_dev_secrets():
    spec = importlib.util.spec_from_file_location(
        "make_dev_secrets", PROJECT_ROOT / "scripts" / "make_dev_secrets.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_make_dev_secrets_creates_files_with_modes_and_never_overwrites(tmp_path: Path) -> None:
    module = _load_make_dev_secrets()
    secrets_dir = tmp_path / "secrets"
    everything = set(module.SECRET_BYTES) | set(module.PLACEHOLDER_SECRETS)
    created = module.ensure_secrets(secrets_dir)
    assert set(created) == everything
    assert stat.S_IMODE(secrets_dir.stat().st_mode) == 0o700
    for name in everything:
        assert stat.S_IMODE((secrets_dir / name).stat().st_mode) == 0o644
    before = {name: (secrets_dir / name).read_text() for name in everything}
    assert module.ensure_secrets(secrets_dir) == []
    assert before == {name: (secrets_dir / name).read_text() for name in everything}


def test_make_dev_secrets_never_overwrites_an_existing_gateway_secret(tmp_path: Path) -> None:
    # The salt key must not change once the Gateway has used it; the DB password is baked into
    # the volume at first initdb; a re-registered key would orphan the spend line.
    module = _load_make_dev_secrets()
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    for name in ("gateway_salt_key", "gateway_db_password", "gateway_master_key", "chat_api_key"):
        (secrets_dir / name).write_text("keep-me", encoding="utf-8")
    created = module.ensure_secrets(secrets_dir)
    assert not {
        "gateway_salt_key",
        "gateway_db_password",
        "gateway_master_key",
        "chat_api_key",
    } & set(created)
    for name in ("gateway_salt_key", "gateway_db_password", "gateway_master_key", "chat_api_key"):
        assert (secrets_dir / name).read_text() == "keep-me"


def test_make_dev_secrets_gateway_keys_satisfy_the_gateway_key_format(tmp_path: Path) -> None:
    module = _load_make_dev_secrets()
    secrets_dir = tmp_path / "secrets"
    module.ensure_secrets(secrets_dir)
    values = {}
    for name in ("gateway_master_key", "gateway_api_key", "gateway_eval_api_key"):
        value = (secrets_dir / name).read_text()
        assert value.startswith("sk-") and len(value) >= 16, name  # the Gateway refuses otherwise
        assert value == value.strip() and value.isascii() and " " not in value
        values[name] = value
    assert len(set(values.values())) == 3, "the master and both scoped keys must differ"
    for name in ("gateway_salt_key", "gateway_db_password"):
        assert len((secrets_dir / name).read_text()) >= 32
    for name, value in module.PLACEHOLDER_SECRETS.items():
        assert (secrets_dir / name).read_text() == value
        assert "placeholder" in value
    assert not [p.name for p in secrets_dir.iterdir() if p.name.startswith("aws_")]


def test_make_dev_secrets_main_prints_no_secret_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module = _load_make_dev_secrets()
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    module.main()
    out = capsys.readouterr()
    for path in (tmp_path / "secrets").iterdir():
        assert path.read_text() not in out.out + out.err, path.name
    assert (tmp_path / ".env.test").exists()


def test_make_dev_secrets_writes_a_private_env_test_with_the_urls_and_gateway_lines(
    tmp_path: Path,
) -> None:
    module = _load_make_dev_secrets()
    secrets_dir, env_test = tmp_path / "secrets", tmp_path / ".env.test"
    module.ensure_secrets(secrets_dir)
    module.write_env_test(secrets_dir, env_test)
    assert stat.S_IMODE(env_test.stat().st_mode) == 0o600
    values = dict(line.split("=", 1) for line in env_test.read_text().splitlines() if "=" in line)
    app_pw = (secrets_dir / "rag_app_password").read_text()
    assert values["RAG_TEST_DATABASE_URL"] == (
        f"postgresql://rag_app:{app_pw}@127.0.0.1:55432/rag_test"
    )
    assert values["RAG_TEST_ADMIN_DATABASE_URL"].startswith("postgresql://rag_owner:")
    assert values["RAG_TEST_GATEWAY_URL"] == "http://127.0.0.1:54000"
    service_key = (secrets_dir / "gateway_api_key").read_text()
    assert values["RAG_TEST_GATEWAY_API_KEY"] == service_key
    assert service_key.startswith("sk-")
    assert set(values) == {
        "RAG_TEST_DATABASE_URL",
        "RAG_TEST_ADMIN_DATABASE_URL",
        "RAG_TEST_GATEWAY_URL",
        "RAG_TEST_GATEWAY_API_KEY",
    }
    # the master and the eval keys are never copied into the test file
    for other in ("gateway_master_key", "gateway_eval_api_key"):
        assert (secrets_dir / other).read_text() not in env_test.read_text()


def test_make_dev_secrets_env_test_follows_a_rotated_service_key(tmp_path: Path) -> None:
    module = _load_make_dev_secrets()
    secrets_dir, env_test = tmp_path / "secrets", tmp_path / ".env.test"
    module.ensure_secrets(secrets_dir)
    (secrets_dir / "gateway_api_key").write_text("sk-rotated-0123456789\n", encoding="utf-8")
    module.write_env_test(secrets_dir, env_test)
    assert "RAG_TEST_GATEWAY_API_KEY=sk-rotated-0123456789\n" in env_test.read_text()


def test_make_dev_secrets_env_test_fails_loudly_without_the_service_key(tmp_path: Path) -> None:
    module = _load_make_dev_secrets()
    secrets_dir = tmp_path / "secrets"
    module.ensure_secrets(secrets_dir)
    (secrets_dir / "gateway_api_key").unlink()
    with pytest.raises(FileNotFoundError):
        module.write_env_test(secrets_dir, tmp_path / ".env.test")
