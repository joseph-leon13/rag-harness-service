"""Role-based access gates.

Static: no code outside `authz/` compares a role by hand (`identity.has_role(...)`), and nothing in
the HTTP layer or the flag store reads the configured admin-claim name. What a caller may DO is
decided by `PolicyEngine.allows/require` and nothing else. The two services that still check the
admin claim themselves (document ownership override, review queue) are listed with their exact
call counts; the list may shrink but never grow.

Behavioural: with a policy whose only role (`probe`) holds no action and which has no default role,
every operation that requires authentication must answer 403 to a `probe` token. A route added
without a `require_action` dependency answers 200/404/422 and fails here, whatever it is named.
"""

import ast
from pathlib import Path
from typing import Any

import pytest

from tests.api.apihelpers import ApiRig
from tests.api.conftest import RigFactory
from tests.api.conftest import make_rig as make_rig  # reuse the API rig fixture as-is
from tests.authz.test_authz_golden_routes import PATH_VALUES, operations, request_kwargs
from tests.fakes import auth_header

SRC = Path(__file__).resolve().parents[2] / "src" / "rag_harness_service"

# Call sites of `.has_role(` outside authz/, per file. These are the service-level checks kept as
# a second line of defence behind the route's `require_action`; they move into the engine with the
# services' own migration, and this table must shrink with them.
HAS_ROLE_ALLOWED = {
    "services/document_policy.py": 2,
    "services/feedback.py": 1,
}
# Directories where the configured admin-claim name must not be read at all.
ADMIN_CLAIM_FREE = ("api", "core/flags.py")


def has_role_calls(root: Path) -> dict[str, int]:
    """`.has_role(...)` calls per file (relative to root), excluding everything under authz/."""
    found: dict[str, int] = {}
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if relative.parts[0] == "authz":
            continue
        count = sum(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "has_role"
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        )
        if count:
            found[relative.as_posix()] = count
    return found


def admin_claim_reads(root: Path, scopes: tuple[str, ...] = ADMIN_CLAIM_FREE) -> list[str]:
    """Attribute reads of `admin_role` inside the scoped files or directories."""
    offenders = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        if not any(relative == s or relative.startswith(s + "/") for s in scopes):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and node.attr == "admin_role":
                offenders.append(f"{relative}:{node.lineno}")
            if isinstance(node, ast.arg) and node.arg == "admin_role":
                offenders.append(f"{relative}:{node.lineno}")
    return offenders


def test_gate_no_hand_written_role_check_outside_authz() -> None:
    assert has_role_calls(SRC) == HAS_ROLE_ALLOWED


def test_gate_the_http_layer_never_reads_the_admin_claim_name() -> None:
    assert admin_claim_reads(SRC) == []


def test_gate_scanners_flag_a_violation_and_ignore_authz(tmp_path: Path) -> None:
    (tmp_path / "authz").mkdir()
    (tmp_path / "authz" / "engine.py").write_text("def f(i):\n    return i.has_role('x')\n")
    (tmp_path / "api").mkdir()
    (tmp_path / "api" / "route.py").write_text(
        "def f(i, settings):\n    return i.has_role(settings.admin_role)\n"
    )
    (tmp_path / "core").mkdir()
    (tmp_path / "core" / "flags.py").write_text("def g(*, admin_role):\n    return admin_role\n")

    assert has_role_calls(tmp_path) == {"api/route.py": 1}
    assert admin_claim_reads(tmp_path) == ["api/route.py:2", "core/flags.py:1"]


# --- behavioural gate ---------------------------------------------------------------------

PROBE_POLICY = """\
version: 1
default_roles: []
roles:
  probe:
    actions: []
rules:
  - {id: clearance, kind: classification_ceiling}
"""


def guarded_operations(app: Any) -> list[tuple[str, str, dict[str, Any]]]:
    """Every operation that declares a security requirement (that is, every non-open one)."""
    return [op for op in operations(app) if op[2].get("security")]


async def test_gate_a_role_with_no_actions_is_refused_on_every_guarded_operation(
    make_rig: RigFactory, tmp_path: Path
) -> None:
    policy = tmp_path / "probe.yaml"
    policy.write_text(PROBE_POLICY, encoding="utf-8")
    rig: ApiRig = await make_rig(authz_policy=str(policy))
    guarded = guarded_operations(rig.app)
    open_paths = {path for _, path, spec in operations(rig.app) if not spec.get("security")}

    assert len(guarded) >= 15  # positive control: the scan sees the API, not an empty list
    assert open_paths == {"/api/v1/health", "/api/v1/ready"}
    refused = {}
    for method, path, spec in guarded:
        response = await rig.client.request(
            method,
            path.format(**PATH_VALUES),
            headers=auth_header(roles=["probe"]),
            **request_kwargs(spec),
        )
        refused[f"{method} {path}"] = response.status_code

    assert {key: code for key, code in refused.items() if code != 403} == {}


async def test_gate_the_probe_rig_really_refuses_a_missing_action_not_the_token(
    make_rig: RigFactory, tmp_path: Path
) -> None:
    # Control: the same app with the built-in policy lets an ordinary token through to the route.
    rig: ApiRig = await make_rig()
    response = await rig.client.get(
        "/api/v1/rag/threads/thread-1/checkpoints", headers=auth_header(roles=["editor"])
    )

    assert response.status_code != 403


@pytest.mark.parametrize("bad_roles", [[], ["unknown"]])
async def test_gate_a_probe_policy_has_no_default_role(
    make_rig: RigFactory, tmp_path: Path, bad_roles: list[str]
) -> None:
    policy = tmp_path / "probe.yaml"
    policy.write_text(PROBE_POLICY, encoding="utf-8")
    rig: ApiRig = await make_rig(authz_policy=str(policy))

    response = await rig.client.get("/api/v1/flags", headers=auth_header(roles=bad_roles))

    assert response.status_code == 403
