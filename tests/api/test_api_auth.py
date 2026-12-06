"""Spec item 5 over HTTP: bearer-only identity, 401 on anything else, no header trust."""

import importlib.util
import re
from pathlib import Path

import pytest

from rag_harness_service.container import create_app
from tests.api.apihelpers import ApiRig
from tests.api.conftest import RigFactory
from tests.fakes import TEST_JWT_SECRET, FakeModelProvider, auth_header, make_settings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
FLAGS_URL = "/api/v1/flags"


def assert_unauthenticated(response) -> None:
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    body = response.json()
    assert body["error"]["code"] == "UNAUTHENTICATED"
    assert set(body["error"]) == {"code", "message", "details"}


async def test_health_and_ready_are_the_only_open_routes(rig: ApiRig) -> None:
    response = await rig.client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "environment": "development", "partition": "aws"}
    ready = await rig.client.get("/api/v1/ready")
    assert (ready.status_code, ready.json()) == (200, {"status": "ready"})


async def test_missing_authorization_header_is_401(rig: ApiRig) -> None:
    assert_unauthenticated(await rig.client.get(FLAGS_URL))


@pytest.mark.parametrize(
    "authorization",
    ["Bearer not-a-jwt", "Bearer ", "Bearer a.b.c", "Basic dXNlcjpwYXNz", "garbage", "Bearer"],
)
async def test_garbage_credentials_are_401(rig: ApiRig, authorization: str) -> None:
    assert_unauthenticated(
        await rig.client.get(FLAGS_URL, headers={"Authorization": authorization})
    )


async def test_expired_token_is_401(rig: ApiRig) -> None:
    headers = auth_header(expires_in=-3600)  # well past the 30 s leeway
    assert_unauthenticated(await rig.client.get(FLAGS_URL, headers=headers))


async def test_wrong_signature_is_401(rig: ApiRig) -> None:
    headers = auth_header(secret="another-secret-" + "y" * 40)
    assert_unauthenticated(await rig.client.get(FLAGS_URL, headers=headers))


async def test_token_without_required_claim_is_401(rig: ApiRig) -> None:
    import jwt

    token = jwt.encode({"sub": "u", "exp": 4_102_444_800}, TEST_JWT_SECRET, algorithm="HS256")
    assert_unauthenticated(
        await rig.client.get(FLAGS_URL, headers={"Authorization": f"Bearer {token}"})
    )


async def test_valid_token_is_accepted(rig: ApiRig) -> None:
    response = await rig.client.get(FLAGS_URL, headers=auth_header())
    assert response.status_code == 200
    assert set(response.json()["flags"]) == {
        "hitl_low_confidence",
        "history_compaction",
        "llm_judge",
        "retrieval_lexical",
        "retrieval_identifier",
        "retrieval_diversity",
    }


async def test_unconfigured_dev_secret_rejects_every_token(make_rig: RigFactory) -> None:
    rig = await make_rig(jwt_secret=None)
    assert_unauthenticated(await rig.client.get(FLAGS_URL, headers=auth_header()))


async def test_tenant_header_does_not_change_the_tenant(rig: ApiRig) -> None:
    """A tenant-a token with `X-Tenant-Id: tenant-b` is still tenant-a, and vice versa."""
    tenant_a = auth_header(tenant_id="tenant-a")
    upload = await rig.ingest(b"some tenant a text", headers=tenant_a)
    job_url = f"/api/v1/rag/ingest/{upload.json()['job_id']}"

    spoofed_as_b = {**tenant_a, "X-Tenant-Id": "tenant-b", "X-Clearance": "restricted"}
    assert (await rig.client.get(job_url, headers=spoofed_as_b)).status_code == 200

    tenant_b = auth_header(tenant_id="tenant-b")
    spoofed_as_a = {**tenant_b, "X-Tenant-Id": "tenant-a"}
    assert (await rig.client.get(job_url, headers=spoofed_as_a)).status_code == 404


async def test_clearance_header_does_not_raise_clearance(rig: ApiRig) -> None:
    headers = {**auth_header(clearance="internal"), "X-Clearance": "restricted"}
    response = await rig.ingest(b"secret text", headers=headers, classification="restricted")
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "CLASSIFICATION_EXCEEDS_CLEARANCE"


HTTP_METHODS = {"get", "post", "put", "patch", "delete"}
# The ONLY unauthenticated operations. Adding to this set is a security decision.
OPEN_ROUTES = {"/api/v1/health", "/api/v1/ready"}


async def test_every_non_health_operation_rejects_missing_credentials(rig: ApiRig) -> None:
    """Chokepoint gate: a route added later without authentication fails here.

    Enumerates every operation from the OpenAPI schema (stable across FastAPI versions, unlike
    walking `app.routes`, where `include_router` is lazy) and calls each one with no credentials.
    """
    operations = [
        (method, path)
        for path, item in rig.app.openapi()["paths"].items()
        if path.startswith("/api/v1")
        for method in item
        if method in HTTP_METHODS
    ]
    assert len(operations) >= 12  # fails loudly if enumeration ever returns nothing

    assert {path for _, path in operations} >= OPEN_ROUTES  # the allowlist names real routes
    not_rejected: list[str] = []
    for method, path in operations:
        if path in OPEN_ROUTES:
            continue
        concrete = re.sub(r"\{[^}]+\}", "x", path)
        response = await rig.client.request(method.upper(), concrete)
        if response.status_code != 401:
            not_rejected.append(f"{method.upper()} {path} -> {response.status_code}")
    assert not_rejected == []


def test_source_never_reads_identity_headers() -> None:
    forbidden = re.compile(r"x-tenant-id|x-clearance", re.IGNORECASE)
    offenders = [
        str(path.relative_to(PROJECT_ROOT))
        for path in SRC_ROOT.rglob("*")
        if path.is_file()
        and path.suffix in {".py", ".md", ".yaml", ".yml", ".toml"}
        and forbidden.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_create_app_refuses_weak_secret_outside_development() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        make_settings(environment="production", jwt_secret="changeme")


def test_create_app_accepts_injected_providers() -> None:
    app = create_app(make_settings(), model_provider=FakeModelProvider())
    assert app.state.container.models is not None


def _load_mint_script():
    spec = importlib.util.spec_from_file_location(
        "mint_dev_token", PROJECT_ROOT / "scripts" / "mint_dev_token.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def test_minted_dev_token_is_accepted_and_carries_the_claims(rig: ApiRig) -> None:
    from rag_harness_service.core.security.identity import Classification

    mint_script = _load_mint_script()
    token = mint_script.mint(
        make_settings(),
        tenant_id="tenant-z",
        user_id="zed",
        clearance=Classification.CONFIDENTIAL,
        roles=["admin"],
        ttl_seconds=60,
    )
    # admin role proves the roles claim survived: PUT /flags is admin only.
    response = await rig.client.put(
        f"{FLAGS_URL}/llm_judge",
        headers={"Authorization": f"Bearer {token}"},
        json={"enabled": True},
    )
    assert response.status_code == 200


def test_mint_script_refuses_without_secret_and_outside_development() -> None:
    from rag_harness_service.core.security.identity import Classification

    mint_script = _load_mint_script()
    kwargs = dict(
        tenant_id="t", user_id="u", clearance=Classification.PUBLIC, roles=[], ttl_seconds=60
    )
    with pytest.raises(SystemExit, match="JWT_SECRET"):
        mint_script.mint(make_settings(jwt_secret=None), **kwargs)
    with pytest.raises(SystemExit, match="development"):
        mint_script.mint(make_settings(environment="staging", jwt_secret="s" * 40), **kwargs)


def test_mint_script_cli_prints_only_a_verifiable_token(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import jwt

    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("JWT_SECRET", TEST_JWT_SECRET)
    exit_code = _load_mint_script().main(
        ["--tenant", "tenant-a", "--user", "alice", "--clearance", "internal", "--roles", "admin,x"]
    )
    token = capsys.readouterr().out.strip()
    claims = jwt.decode(token, TEST_JWT_SECRET, algorithms=["HS256"])
    assert exit_code == 0
    assert (claims["tenant_id"], claims["sub"], claims["roles"]) == (
        "tenant-a",
        "alice",
        ["admin", "x"],
    )


def test_env_example_lists_every_setting_with_an_empty_value() -> None:
    from rag_harness_service.core.config import Settings

    assignments = {}
    for line in (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            name, _, value = line.partition("=")
            assignments[name.strip()] = value.strip()
    assert set(assignments) == {name.upper() for name in Settings.model_fields}
    assert {name: value for name, value in assignments.items() if value} == {}  # no secrets
