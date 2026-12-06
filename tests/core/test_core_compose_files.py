"""Static gates for the container files: no containers or network needed (YAML and text only)."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
COMPOSE = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
SERVICES = COMPOSE["services"]
SECRET_KEY = re.compile(r"PASSWORD|SECRET|KEY", re.IGNORECASE)


def dockerfile_instructions() -> list[str]:
    """Logical Dockerfile lines (continuations joined, comments dropped)."""
    joined = re.sub(r"\\\n", " ", DOCKERFILE)
    return [ln.strip() for ln in joined.splitlines() if ln.strip() and not ln.startswith("#")]


def test_project_name_volume_and_network_are_explicit():
    assert COMPOSE["name"] == "rag-harness"
    assert COMPOSE["volumes"]["pgdata"]["name"] == "rag-harness-pgdata"
    assert COMPOSE["networks"]["backend"]["name"] == "rag-harness-backend"


def test_every_published_port_is_loopback_only_and_no_host_networking():
    published = [p for svc in SERVICES.values() for p in svc.get("ports", [])]
    assert published, "expected the db and app ports"
    assert all(str(p).startswith("127.0.0.1:") for p in published)
    assert {"127.0.0.1:58000:8000", "127.0.0.1:55432:5432"} <= {str(p) for p in published}
    assert all(svc.get("network_mode") != "host" for svc in SERVICES.values())
    assert all("privileged" not in svc for svc in SERVICES.values())


def test_no_literal_secret_in_any_environment_block():
    for name, svc in SERVICES.items():
        environment = svc.get("environment", {})
        pairs = (
            environment.items()
            if isinstance(environment, dict)
            else (item.partition("=")[::2] for item in environment)
        )
        for key, value in pairs:
            if SECRET_KEY.search(key):
                # Only *_FILE pointers (postgres image) may name a secret; never a literal value.
                assert key.endswith("_FILE") and str(value).startswith("/run/secrets/"), (
                    name,
                    key,
                )


def test_database_urls_carry_no_password():
    for svc in SERVICES.values():
        for key, value in svc.get("environment", {}).items():
            if key.endswith("DATABASE_URL"):
                assert re.fullmatch(r"postgresql://[a-z_]+@db:5432/rag", value), key


def test_secrets_are_files_and_least_privilege_per_service():
    assert all(set(spec) == {"file"} for spec in COMPOSE["secrets"].values())

    def targets(service: str) -> set[str]:
        return {
            s if isinstance(s, str) else s.get("target", s["source"])
            for s in SERVICES[service]["secrets"]
        }

    assert targets("app") == {"database_password", "jwt_secret"}
    assert targets("migrate") == {"migration_database_password"}
    owner = [s for s in SERVICES["migrate"]["secrets"] if isinstance(s, dict)][0]
    assert owner["source"] == "rag_owner_password"


def test_profiles_and_startup_ordering():
    assert set(SERVICES["db"]["profiles"]) == {"dev", "test"}
    assert SERVICES["migrate"]["profiles"] == ["dev"]
    assert SERVICES["app"]["profiles"] == ["dev"]
    assert SERVICES["app"]["depends_on"]["db"]["condition"] == "service_healthy"
    assert SERVICES["app"]["depends_on"]["migrate"]["condition"] == "service_completed_successfully"
    assert SERVICES["migrate"]["depends_on"]["db"]["condition"] == "service_healthy"
    assert SERVICES["migrate"]["restart"] == "no"


def test_app_and_migrate_are_hardened():
    for name in ("app", "migrate"):
        svc = SERVICES[name]
        assert svc["read_only"] is True, name
        assert svc["cap_drop"] == ["ALL"], name
        assert "no-new-privileges:true" in svc["security_opt"], name
    assert any(str(t).startswith("/tmp") for t in SERVICES["app"]["tmpfs"])


def test_stop_grace_period_covers_uvicorn_graceful_shutdown():
    match = re.search(r"--timeout-graceful-shutdown\W+(\d+)", DOCKERFILE)
    assert match, "uvicorn graceful shutdown timeout missing"
    grace = int(SERVICES["app"]["stop_grace_period"].rstrip("s"))
    assert int(match.group(1)) < grace


def test_db_image_is_pinned_by_digest():
    assert re.search(r"@sha256:[0-9a-f]{64}$", SERVICES["db"]["image"])


def test_dockerfile_pins_bases_by_digest():
    from_lines = [ln for ln in dockerfile_instructions() if ln.startswith("FROM ")]
    assert from_lines
    default_python = re.search(r"^ARG PYTHON_IMAGE=(\S+)", DOCKERFILE, re.MULTILINE)
    assert default_python and re.search(r"@sha256:[0-9a-f]{64}$", default_python.group(1))
    for line in from_lines:
        ref = line.split()[1]
        assert ref == "${PYTHON_IMAGE}" or re.search(r"@sha256:[0-9a-f]{64}$", ref), line


def test_dockerfile_runs_non_root_with_numeric_user_and_healthcheck():
    users = [ln for ln in dockerfile_instructions() if ln.startswith("USER ")]
    assert users and re.fullmatch(r"USER 10001:10001", users[-1])
    runtime = DOCKERFILE.split("AS runtime", 1)[1]
    assert runtime.rindex("USER 10001:10001") > runtime.index("COPY --from=builder")
    assert any(ln.startswith("HEALTHCHECK ") for ln in dockerfile_instructions())
    assert "/api/v1/health" in DOCKERFILE


def test_dockerfile_has_no_secret_looking_arg_or_env():
    for line in dockerfile_instructions():
        if line.startswith(("ARG ", "ENV ")):
            names = re.findall(r"([A-Z][A-Z0-9_]*)=", line)
            for name in names:
                assert name == "RAG_SECRETS_DIR" or not SECRET_KEY.search(name), line


def test_dockerfile_uv_and_runtime_settings():
    for needle in (
        "UV_COMPILE_BYTECODE=1",
        "UV_LINK_MODE=copy",
        "UV_PYTHON_DOWNLOADS=0",
        "UV_NO_DEV=1",
        "LANGGRAPH_STRICT_MSGPACK=true",
        "RAG_SECRETS_DIR=/run/secrets",
        "uv sync --locked --no-install-project --no-editable",
    ):
        assert needle in DOCKERFILE, needle
    # The venv is copied root-owned (no --chown): the app user cannot modify the code.
    assert not re.search(r"COPY[^\n]*--chown", DOCKERFILE)


def test_dockerignore_covers_secrets_and_local_state():
    entries = {
        ln.strip()
        for ln in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith("#")
    }
    assert {".env", ".env.*", "!.env.example", "secrets/", ".venv", ".git", ".kt/", ".claude/"} <= (
        entries
    )


def test_gitignore_keeps_secrets_and_compose_env_untracked():
    entries = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert {"secrets/", "compose.env", ".env.*"} <= set(entries)


def test_example_env_files_hold_no_secret_values():
    for name in (".env.example", "compose.env.example"):
        for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                key, _, value = line.partition("=")
                if SECRET_KEY.search(key):
                    assert not value.strip(), (name, key)


def test_readme_docker_commands_reference_real_files():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Run with Docker", 1)[1].split("\n## ", 1)[0]
    for relative in (
        "scripts/make_dev_secrets.py",
        "compose.env.example",
        "src/rag_harness_service/migrations/versions/",
        "docker/postgres/initdb/",
    ):
        assert relative in section, relative
        assert (ROOT / relative).exists(), relative
    assert "docker volume prune" in section and "Never" in section
    assert "docker compose --profile dev up -d" in section
