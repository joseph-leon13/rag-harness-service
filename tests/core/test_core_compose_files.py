"""Static gates for the container files: no containers or network needed (YAML and text only)."""

import json
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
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
    assert {"127.0.0.1:58000:8000", "127.0.0.1:55432:5432", "127.0.0.1:54000:4000"} <= {
        str(p) for p in published
    }
    # Only these services publish anything: the Gateway database, the bootstrap and the collector
    # never do; the two telemetry viewers publish their UI only.
    assert {name for name, svc in SERVICES.items() if svc.get("ports")} == {
        "db",
        "app",
        "gateway",
        "jaeger",
        "prometheus",
    }
    assert SERVICES["gateway"]["ports"] == ["127.0.0.1:54000:4000"]
    assert SERVICES["jaeger"]["ports"] == ["127.0.0.1:56686:16686"]
    assert SERVICES["prometheus"]["ports"] == ["127.0.0.1:59090:9090"]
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

    assert targets("app") == {"database_password", "jwt_secret", "gateway_api_key"}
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
    for name in ("app", "migrate", "gateway-bootstrap"):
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
    assert {
        ".env",
        ".env.*",
        "!.env.example",
        "secrets/",
        ".venv",
        ".git",
        ".kt/",
        ".claude/",
        "gateway.env",
    } <= entries


def test_gitignore_keeps_secrets_and_compose_env_untracked():
    entries = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert {"secrets/", "compose.env", "gateway.env", ".env.*"} <= set(entries)
    assert "gateway.env.example" not in entries


def test_example_env_files_hold_no_secret_values():
    for name in (".env.example", "compose.env.example", "gateway.env.example"):
        for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                key, _, value = line.partition("=")
                if SECRET_KEY.search(key):
                    assert not value.strip(), (name, key)


def test_documented_docker_commands_reference_real_files():
    running = (ROOT / "docs/RUNNING.md").read_text(encoding="utf-8")
    section = running.split("## Run with Docker", 1)[1].split("\n## ", 1)[0]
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


# --- Gateway stack (ADR 0002) ---

GATEWAY_IMAGE = re.compile(r"ghcr\.io/berriai/litellm:v\d+\.\d+\.\d+@sha256:[0-9a-f]{64}")
COMPOSE_TEXT = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
CONFIG = yaml.safe_load((ROOT / "docker/litellm/config.yaml").read_text(encoding="utf-8"))
KEYS = yaml.safe_load((ROOT / "docker/litellm/keys.yaml").read_text(encoding="utf-8"))
MASTER_KEY_SECRET = "gateway_master_key"
# Names a provider, an upstream server or a local-model library is configured through. Only the
# `gateway` service may carry any of them; the app holds a scoped Gateway key and nothing else.
PROVIDER_VARIABLE = re.compile(
    r"^(AWS_|OPENAI_|ANTHROPIC_|AZURE_|GOOGLE_|GEMINI_|VERTEX_|COHERE_|MISTRAL_|GROQ_|BEDROCK_|"
    r"HF_|HUGGINGFACE_|OPENROUTER_|LANGSMITH_|LANGCHAIN_)|^(CHAT|EMBEDDING)_API_(BASE|KEY)",
)
PROVIDER_SECRETS = {"chat_api_key", "embedding_api_key"}
NON_GATEWAY = ("db", "migrate", "gateway-db", "gateway-bootstrap", "app")


def env_keys(service: str) -> set[str]:
    environment = SERVICES[service].get("environment", {})
    if isinstance(environment, dict):
        return set(environment)
    return {item.partition("=")[0] for item in environment}


def secret_sources(service: str) -> set[str]:
    return {s if isinstance(s, str) else s["source"] for s in SERVICES[service].get("secrets", [])}


def test_gateway_image_is_pinned_by_tag_and_index_digest_with_the_unrun_cosign_command():
    assert GATEWAY_IMAGE.fullmatch(SERVICES["gateway"]["image"])
    # The signature is keyless; the command must be on record and honestly marked as not run.
    for needle in (
        "cosign verify",
        "--certificate-identity https://github.com/BerriAI/project-releaser/.github/workflows/release.yml@refs/heads/main",
        "--certificate-oidc-issuer https://token.actions.githubusercontent.com",
        "NOT YET RUN",
        "ghcr.io/berriai/litellm@sha256:" + SERVICES["gateway"]["image"].split("@sha256:")[1],
    ):
        assert needle in COMPOSE_TEXT, needle
    assert "--key" not in COMPOSE_TEXT.split("cosign verify", 1)[1].split("image:", 1)[0]


def test_gateway_image_command_and_entrypoint_match_the_verified_image_contract():
    gateway = SERVICES["gateway"]
    # The image has ENTRYPOINT ["/app/docker-entrypoint.sh"] and no CMD.
    assert gateway["entrypoint"] == ["/bin/sh", "/entrypoint.sh", "/app/docker-entrypoint.sh"]
    assert gateway["command"] == ["--config", "/app/config.yaml", "--port", "4000"]
    volumes = {v.split(":")[1]: v for v in gateway["volumes"]}
    assert volumes["/entrypoint.sh"].endswith(":ro") and volumes["/app/config.yaml"].endswith(":ro")
    assert volumes["/entrypoint.sh"].startswith("./docker/litellm/entrypoint.sh:")
    assert volumes["/app/config.yaml"].startswith("./docker/litellm/config.yaml:")


def test_gateway_fixed_environment_and_no_database_url():
    environment = SERVICES["gateway"]["environment"]
    assert environment["LITELLM_MODE"] == "PRODUCTION"
    for name in (
        "DISABLE_ADMIN_UI",
        "NO_DOCS",
        "NO_OPENAPI",
        "LITELLM_OFFLINE_MODE",
        "LITELLM_LOCAL_MODEL_COST_MAP",
        "LITELLM_TELEMETRY_DISABLED",
    ):
        assert str(environment[name]).lower() == "true", name
    # The image builds its URL from the discrete variables (quoting the password): no composed URL,
    # no password-character restriction, and the schema step must not be disabled.
    assert {"DATABASE_URL", "DISABLE_SCHEMA_UPDATE", "PRISMA_BINARY_CACHE_DIR"}.isdisjoint(
        environment
    )
    assert environment["DATABASE_HOST"] == "gateway-db"
    assert environment["DATABASE_PASSWORD_FILE"] == "/run/secrets/gateway_db_password"


def test_gateway_file_contract_ties_env_secrets_and_the_config_together():
    environment = SERVICES["gateway"]["environment"]
    file_env = set(environment["GATEWAY_FILE_ENV"].split())
    required = set(environment["GATEWAY_REQUIRED_ENV"].split())
    pointers = {key for key in environment if key.endswith("_FILE")}
    assert pointers == {f"{name}_FILE" for name in file_env}
    assert file_env <= required and "LITELLM_MASTER_KEY" in required
    mounted = {
        s if isinstance(s, str) else s.get("target", s["source"])
        for s in SERVICES["gateway"]["secrets"]
    }
    assert {Path(environment[pointer]).name for pointer in pointers} == mounted
    for pointer in pointers:
        assert environment[pointer] == f"/run/secrets/{Path(environment[pointer]).name}"
    refs = set(re.findall(r"os\.environ/([A-Z][A-Z0-9_]*)", json.dumps(CONFIG)))
    assert refs and refs <= required, "every os.environ/ reference in the config must be required"
    # What else is required is the database wiring the image reads itself.
    database = {"LITELLM_SALT_KEY", "DATABASE_PASSWORD", "DATABASE_HOST", "DATABASE_USERNAME"}
    assert required - refs == database | {"DATABASE_NAME"}


def test_gateway_posture_and_the_read_only_root():
    gateway = SERVICES["gateway"]
    assert gateway["cap_drop"] == ["ALL"]
    assert "no-new-privileges:true" in gateway["security_opt"]
    assert gateway["read_only"] is True  # verified by real boots: see the comment in compose
    tmpfs_paths = {str(t).split(":")[0] for t in gateway["tmpfs"]}
    assert {"/tmp", "/app/.cache", "/var/lib/litellm", "/var/run/litellm"} <= tmpfs_paths
    migration_dir = gateway["environment"]["LITELLM_MIGRATION_DIR"]
    assert migration_dir in tmpfs_paths
    # Engines are baked at /opt/prisma/binaries (offline mode on): never overlay them.
    assert not any("prisma" in str(t) for t in gateway["tmpfs"])
    assert gateway["restart"] == "unless-stopped" and SERVICES["gateway"].get("privileged") is None


def test_gateway_healthcheck_requires_a_connected_database_not_a_bare_200():
    test = SERVICES["gateway"]["healthcheck"]["test"]
    assert test[:3] == ["CMD", "python", "-c"] and "curl" not in " ".join(test)
    assert "/health/readiness" in test[3] and "'connected'" in test[3] and "'healthy'" in test[3]


def test_gatewaydb_isolation():
    networks = COMPOSE["networks"]
    assert networks["gatewaydb"]["name"] == "rag-harness-gatewaydb"
    assert networks["gatewaydb"].get("internal") is True
    on_gatewaydb = {n for n, svc in SERVICES.items() if "gatewaydb" in svc.get("networks", [])}
    assert on_gatewaydb == {"gateway", "gateway-db"}
    assert set(SERVICES["gateway-db"]["networks"]) == {"gatewaydb"}
    assert set(SERVICES["gateway"]["networks"]) == {"gatewayfront", "gatewaydb", "telemetry"}
    assert SERVICES["gateway-bootstrap"]["networks"] == ["gatewayfront"]
    assert set(SERVICES["app"]["networks"]) == {"backend", "gatewayfront", "telemetry"}
    for name in ("db", "migrate"):
        assert SERVICES[name]["networks"] == ["backend"], name
    assert COMPOSE["networks"]["gatewayfront"]["name"] == "rag-harness-gatewayfront"
    assert not COMPOSE["networks"]["gatewayfront"].get("internal")  # the Gateway needs egress
    assert COMPOSE["volumes"]["gwdata"]["name"] == "rag-harness-gwdata"
    assert SERVICES["gateway-db"]["volumes"] == ["gwdata:/var/lib/postgresql/data"]
    assert not any(
        "gwdata" in str(v)
        for n, svc in SERVICES.items()
        if n != "gateway-db"
        for v in svc.get("volumes", [])
    )
    assert not SERVICES["gateway-db"].get("ports")
    assert secret_sources("gateway-db") == {"gateway_db_password"}


def test_master_key_is_mounted_in_exactly_gateway_and_gateway_bootstrap():
    holders = {name for name in SERVICES if MASTER_KEY_SECRET in secret_sources(name)}
    assert holders == {"gateway", "gateway-bootstrap"}
    # ... and its value is never named by an environment variable of any other service.
    for name in NON_GATEWAY:
        assert not any("MASTER_KEY" in key for key in env_keys(name)), name


def test_no_provider_variable_or_secret_outside_the_gateway_service():
    for name in NON_GATEWAY:
        offending = {key for key in env_keys(name) if PROVIDER_VARIABLE.match(key)}
        assert not offending, (name, offending)
        assert PROVIDER_SECRETS.isdisjoint(secret_sources(name)), name
        assert not any(s.startswith("aws_") for s in secret_sources(name)), name
    assert PROVIDER_SECRETS <= secret_sources("gateway")
    example = (ROOT / "compose.env.example").read_text(encoding="utf-8")
    assert not any(PROVIDER_VARIABLE.match(line) for line in example.splitlines())


def test_gateway_bootstrap_secrets_policy_mount_and_ordering():
    bootstrap = SERVICES["gateway-bootstrap"]
    assert secret_sources("gateway-bootstrap") == {
        "gateway_master_key",
        "gateway_api_key",
        "gateway_eval_api_key",
    }
    # Every secret file the key policy names is mounted into the bootstrap, and nothing else is.
    assert {key["secret"] for key in KEYS["keys"]} == secret_sources("gateway-bootstrap") - {
        MASTER_KEY_SECRET
    }
    assert bootstrap["volumes"] == ["./docker/litellm/keys.yaml:/etc/rag-gateway/keys.yaml:ro"]
    assert bootstrap["environment"]["GATEWAY_POLICY_PATH"] == "/etc/rag-gateway/keys.yaml"
    assert bootstrap["environment"]["GATEWAY_BOOTSTRAP_URL"] == "http://gateway:4000"
    assert bootstrap["depends_on"]["gateway"]["condition"] == "service_healthy"
    assert bootstrap["restart"] == "no" and bootstrap["healthcheck"] == {"disable": True}
    assert bootstrap["command"] == ["python", "-m", "rag_harness_service.gateway.bootstrap"]


def test_gateway_profiles_and_app_ordering():
    for name in ("gateway-db", "gateway", "gateway-bootstrap"):
        assert set(SERVICES[name]["profiles"]) == {"dev", "gateway"}, name
    assert "test" not in SERVICES["gateway"]["profiles"]  # the unit suite never needs a Gateway
    assert SERVICES["gateway"]["depends_on"]["gateway-db"]["condition"] == "service_healthy"
    depends = SERVICES["app"]["depends_on"]
    assert depends["gateway"]["condition"] == "service_healthy"
    assert depends["gateway-bootstrap"]["condition"] == "service_completed_successfully"
    # `gateway` profile = the three Gateway services only.
    assert {n for n, svc in SERVICES.items() if "gateway" in svc["profiles"]} == {
        "gateway-db",
        "gateway",
        "gateway-bootstrap",
    }


def test_compose_secret_files_match_what_the_dev_secrets_script_creates():
    import importlib.util

    spec = importlib.util.spec_from_file_location("mds", ROOT / "scripts" / "make_dev_secrets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    declared = {Path(secret["file"]).name for secret in COMPOSE["secrets"].values()}
    assert declared == set(module.SECRET_BYTES) | set(module.PLACEHOLDER_SECRETS)
    assert {
        name for name, spec in COMPOSE["secrets"].items() if Path(spec["file"]).name != name
    } == set()


def reachability() -> dict[str, set[str]]:
    """Which services can talk to which: two services are adjacent iff they share a network."""
    members: dict[str, set[str]] = {}
    for name, svc in SERVICES.items():
        for network in svc.get("networks", []):
            members.setdefault(network, set()).add(name)
    return {
        name: {
            other for network, group in members.items() if name in group for other in group - {name}
        }
        for name in SERVICES
    }


def test_the_reachability_graph_is_exactly_the_intended_one():
    # The Gateway can reach neither the tenant database nor the migrator; the app cannot reach the
    # Gateway's database; the bootstrap talks to the Gateway only.
    # Telemetry: the app and the Gateway reach the collector only; only the collector reaches
    # the viewers, so nothing can write to them past its filters. The viewers also share a
    # UI-only network with each other (it exists to publish their ports).
    assert reachability() == {
        "db": {"migrate", "app"},
        "migrate": {"db", "app"},
        "app": {"db", "migrate", "gateway", "gateway-bootstrap", "otel-collector"},
        "gateway": {"app", "gateway-bootstrap", "gateway-db", "otel-collector"},
        "gateway-bootstrap": {"app", "gateway"},
        "gateway-db": {"gateway"},
        "otel-collector": {"app", "gateway", "jaeger", "prometheus"},
        "jaeger": {"otel-collector", "prometheus"},
        "prometheus": {"otel-collector", "jaeger"},
    }
    assert "backend" not in SERVICES["gateway"]["networks"]
    networks = COMPOSE["networks"]
    assert networks["telemetry"] == {"name": "rag-harness-telemetry", "internal": True}
    assert networks["telemetrystore"] == {"name": "rag-harness-telemetry-store", "internal": True}
    on_ui = {n for n, svc in SERVICES.items() if "telemetryui" in svc.get("networks", [])}
    assert on_ui == {"jaeger", "prometheus"}
    assert SERVICES["otel-collector"]["networks"] == ["telemetry", "telemetrystore"]


def test_app_secret_sources_are_checked_not_only_targets():
    allowed = {
        ("rag_app_password", "database_password"),
        ("jwt_secret", "jwt_secret"),
        ("gateway_api_key", "gateway_api_key"),
    }
    pairs = {
        (s, s) if isinstance(s, str) else (s["source"], s.get("target", s["source"]))
        for s in SERVICES["app"]["secrets"]
    }
    assert pairs == allowed


def volume_sources(svc: dict) -> list[str]:
    return [
        str(v).split(":")[0] if isinstance(v, str) else str(v.get("source"))
        for v in svc.get("volumes", [])
    ]


def volume_targets(svc: dict) -> list[str]:
    return [
        (str(v).split(":") + [""])[1] if isinstance(v, str) else str(v.get("target"))
        for v in svc.get("volumes", [])
    ]


def test_no_service_mounts_the_secrets_dir_the_docker_socket_or_the_host_root():
    # Short ("src:dst") and long (mapping) syntax alike, on every service.
    for name, svc in SERVICES.items():
        for source, target, volume in zip(
            volume_sources(svc), volume_targets(svc), svc.get("volumes", []), strict=True
        ):
            assert "secrets" not in source, (name, volume)
            assert "docker.sock" not in source + target, (name, volume)
            assert "/var/run/docker" not in source + target, (name, volume)
            assert source not in ("/", ".", "..", "~", "$HOME", "/home", "None", ""), (name, volume)
        assert not svc.get("volumes_from"), name
    assert set(volume_sources(SERVICES["gateway"])) == {
        "./docker/litellm/entrypoint.sh",
        "./docker/litellm/config.yaml",
    }
    assert volume_sources(SERVICES["gateway-bootstrap"]) == ["./docker/litellm/keys.yaml"]
    assert volume_sources(SERVICES["app"]) == []


def test_no_service_gains_privileges_a_hardened_one_lacks():
    for name, svc in SERVICES.items():
        assert not svc.get("cap_add"), name
        assert str(svc.get("user", "10001")).split(":")[0] not in ("root", "0"), name
        for forbidden in (
            "pid",
            "ipc",
            "network_mode",
            "privileged",
            "devices",
            "userns_mode",
            "cgroup",
        ):
            assert forbidden not in svc, (name, forbidden)
        assert not any("unconfined" in str(o) for o in svc.get("security_opt", [])), name
    for name in ("gateway", "gateway-bootstrap", "app", "migrate"):
        assert SERVICES[name]["cap_drop"] == ["ALL"], name


def test_env_files_never_point_at_a_secrets_file_and_hold_only_known_names():
    entries: dict[str, list[str]] = {}
    for name, svc in SERVICES.items():
        for entry in svc.get("env_file", []):
            path = entry if isinstance(entry, str) else entry["path"]
            entries.setdefault(name, []).append(path)
            assert "secrets" not in path, (name, path)
    assert entries == {"app": ["./compose.env"], "gateway": ["./gateway.env"]}


def test_no_service_carries_a_literal_gateway_style_key_under_any_variable_name():
    for name, svc in SERVICES.items():
        environment = svc.get("environment", {})
        values = (
            environment.values()
            if isinstance(environment, dict)
            else (item.partition("=")[2] for item in environment)
        )
        for value in values:
            assert not re.search(r"\bsk-[A-Za-z0-9]", str(value)), name
            assert not re.search(r"(AKIA[0-9A-Z]{8}|AIza[0-9A-Za-z_-]{8}|Bearer )", str(value)), (
                name
            )


def test_each_database_password_comes_from_its_own_secret():
    assert SERVICES["gateway-db"]["environment"]["POSTGRES_PASSWORD_FILE"] == (
        "/run/secrets/gateway_db_password"
    )
    assert SERVICES["db"]["environment"]["POSTGRES_PASSWORD_FILE"] == (
        "/run/secrets/postgres_superuser_password"
    )
    assert secret_sources("gateway-db") == {"gateway_db_password"}
    assert "gateway_db_password" not in secret_sources("db")
    assert "gateway_db_password" in secret_sources("gateway")
    assert SERVICES["gateway"]["environment"]["DATABASE_PASSWORD_FILE"] == (
        "/run/secrets/gateway_db_password"
    )


def run_healthcheck(status: int, body: bytes) -> int:
    """Executes the compose healthcheck command, unchanged except for the port, against a stub."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server API
            assert self.path == "/health/readiness"
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            return None

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        script = SERVICES["gateway"]["healthcheck"]["test"][3]
        assert "127.0.0.1:4000" in script
        script = script.replace("127.0.0.1:4000", f"127.0.0.1:{server.server_port}")
        return subprocess.run(
            [sys.executable, "-c", script], capture_output=True, timeout=30
        ).returncode
    finally:
        server.shutdown()
        server.server_close()


def test_the_gateway_healthcheck_command_really_requires_healthy_and_connected():
    ok = json.dumps({"status": "healthy", "db": "connected"}).encode()
    assert run_healthcheck(200, ok) == 0
    for body in (
        {"status": "healthy", "db": "Not connected"},
        {"status": "healthy", "db": "stalled"},
        {"status": "healthy", "db": "disconnected"},
        {"status": "healthy"},
        {"status": "unhealthy", "db": "connected"},
        {"db": "connected"},
    ):
        assert run_healthcheck(200, json.dumps(body).encode()) == 1, body
    assert run_healthcheck(503, ok) == 1
    assert run_healthcheck(404, ok) == 1
    assert run_healthcheck(200, b"not json") == 1
    assert run_healthcheck(200, b"[]") == 1


# ---- the app's Gateway wiring, and exact mounts -----------------------------------------------


def test_app_reaches_the_gateway_by_service_name_over_a_shared_network_not_a_host_mapping():
    from urllib.parse import urlsplit

    url = urlsplit(SERVICES["app"]["environment"]["GATEWAY_BASE_URL"])
    published = {str(p).split(":")[-1] for p in SERVICES["gateway"]["ports"]}

    assert (url.scheme, url.hostname, url.port, url.path) == ("http", "gateway", 4000, "/v1")
    assert url.hostname in SERVICES  # a compose service name, resolved by Docker DNS
    assert str(url.port) in published  # the CONTAINER port (4000), not the host one (54000)
    assert url.port != 54000
    assert set(SERVICES["app"]["networks"]) & set(SERVICES["gateway"]["networks"]) == {
        "gatewayfront",
        "telemetry",  # the internal telemetry network; the Gateway is reached on gatewayfront
    }
    assert "gateway_api_key" in {
        s if isinstance(s, str) else s["source"] for s in SERVICES["app"]["secrets"]
    }


def test_the_app_environment_names_are_settings_or_file_pointers():
    from rag_harness_service.core.config import Settings

    fields = {name.upper() for name in Settings.model_fields}
    for key in SERVICES["app"]["environment"]:
        assert key in fields or key.endswith("_FILE"), key
    assert {"GATEWAY_BASE_URL", "STORAGE_BACKEND", "CHECKPOINTER", "DATABASE_URL"} <= set(
        SERVICES["app"]["environment"]
    )


def test_the_app_environment_loads_as_valid_settings():
    from rag_harness_service.core.config import Settings

    environment = SERVICES["app"]["environment"]
    values = {key.lower(): value for key, value in environment.items()}
    settings = Settings(_env_file=None, gateway_api_key="sk-test-key-0123456789", **values)

    assert settings.gateway_base_url == "http://gateway:4000/v1"


def test_the_exact_mounts_of_every_service():
    # Pinned, not denylisted: a mount of ANY ancestor of secrets/ (".", "..", a parent directory)
    # or any new mount fails here, whatever its spelling.
    mounts = {name: [str(v) for v in svc.get("volumes", [])] for name, svc in SERVICES.items()}

    assert mounts == {
        "db": [
            "pgdata:/var/lib/postgresql/data",
            "./docker/postgres/initdb:/docker-entrypoint-initdb.d:ro",
        ],
        "migrate": [],
        "gateway-db": ["gwdata:/var/lib/postgresql/data"],
        "gateway": [
            "./docker/litellm/entrypoint.sh:/entrypoint.sh:ro",
            "./docker/litellm/config.yaml:/app/config.yaml:ro",
        ],
        "gateway-bootstrap": ["./docker/litellm/keys.yaml:/etc/rag-gateway/keys.yaml:ro"],
        "app": [],
        "otel-collector": ["./docker/otel/collector.yaml:/etc/otelcol/config.yaml:ro"],
        "jaeger": ["./docker/otel/jaeger.yaml:/etc/jaeger/config.yaml:ro"],
        "prometheus": ["./docker/otel/prometheus.yml:/etc/prometheus/prometheus.yml:ro"],
    }


def test_app_migrate_and_bootstrap_share_one_image_built_from_the_same_source():
    # gateway-bootstrap runs bootstrap.py from the app image: one rebuild must refresh all three.
    builds = {name: SERVICES[name].get("build") for name in ("app", "migrate", "gateway-bootstrap")}

    assert all(build == {"context": ".", "target": "runtime"} for build in builds.values())
    assert {SERVICES[name]["image"] for name in builds} == {"rag-harness-service:dev"}
    assert "rebuild" in (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
