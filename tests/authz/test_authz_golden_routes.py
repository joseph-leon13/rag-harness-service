"""Route and role matrix golden: every OpenAPI operation x token kind -> HTTP status.

The operation list is derived from `app.openapi()` at test time and must equal the golden's list,
so a new route without a row fails here. Each operation gets one minimal well-formed request
(syntactically valid path params and bodies); a 404 or 422 is a legitimate recorded outcome, the
point is that the status is pinned. Every operation runs on a fresh in-process app over fakes, so
the requests are deterministic and have no external side effects.

Token kinds: no token; a valid token with no roles; roles ["admin"]; roles ["editor"]; a valid token
for another tenant; roles ["platform_admin"] (the operator role: flags only).

Role enforcement is in: against the pre-enforcement golden the no-role, admin, editor and other-
tenant columns are unchanged except `PUT /api/v1/flags/{name}` for admin (200 -> 403): only a
platform admin writes flags now. The `admin` column still differs from the no-role column on the
routes only an admin may use (evals run, feedback candidates and review).

Regenerate with RAG_REGEN_GOLDEN=1 (rewrites the fixture from the current code, then
compares) and review the diff by hand.
"""

import json
import os
from pathlib import Path
from typing import Any

from tests.api.apihelpers import ApiRig
from tests.api.conftest import RigFactory
from tests.api.conftest import make_rig as make_rig  # reuse the API rig fixture as-is
from tests.fakes import auth_header

GOLDEN_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "authz" / "routes_golden.json"
PATH_VALUES = {
    "doc_id": "doc-1",
    "job_id": "job-1",
    "thread_id": "thread-1",
    "feedback_id": "fb-1",
    "name": "llm_judge",  # a name in the flag allowlist, so an authorized toggle succeeds
}
JSON_BODIES: dict[str, dict[str, Any]] = {
    "EvalRunRequest": {"samples": [{"question": "q"}], "mode": "retrieval_only"},
    "FeedbackRequest": {"trace_id": "trace-1", "rating": "up"},
    "FlagUpdateRequest": {"enabled": True},
    "QueryRequest": {"question": "what is the retention policy"},
    "ReclassifyRequest": {"classification": "internal"},
    "ResumeRequest": {"approved": True},
    "ReviewRequest": {"decision": "reject"},
    "RewindRequest": {"checkpoint_id": "cp-1"},
}
TOKEN_KINDS = ("no_token", "no_roles", "admin", "editor", "other_tenant", "platform_admin")


def headers_for(kind: str) -> dict[str, str]:
    match kind:
        case "no_token":
            return {}
        case "no_roles":
            return auth_header()
        case "admin":
            return auth_header(roles=["admin"])
        case "editor":
            return auth_header(roles=["editor"])
        case "platform_admin":
            return auth_header(roles=["platform_admin"])
        case "other_tenant":
            return auth_header(tenant_id="tenant-b", user_id="user-2")
    raise AssertionError(kind)


def operations(app: Any) -> list[tuple[str, str, dict[str, Any]]]:
    found = []
    for path, item in app.openapi()["paths"].items():
        for method, spec in item.items():
            found.append((method.upper(), path, spec))
    return sorted(found, key=lambda op: (op[1], op[0]))


def request_kwargs(spec: dict[str, Any]) -> dict[str, Any]:
    content = spec.get("requestBody", {}).get("content", {})
    if "multipart/form-data" in content:
        return {
            "files": {"file": ("doc.txt", b"the retention policy keeps invoices", "text/plain")},
            "data": {"classification": "internal"},
        }
    if "application/json" in content:
        ref = content["application/json"]["schema"]["$ref"]
        return {"json": JSON_BODIES[ref.rsplit("/", 1)[1]]}
    return {}


# Extra rows for the same operation with a different path value: (method, path, suffix, values).
VARIANTS = (("PUT", "/api/v1/flags/{name}", "#unknown", {"name": "not_a_flag"}),)


async def statuses_for(
    rig: ApiRig, method: str, path: str, spec: dict[str, Any], values: dict[str, str]
) -> dict[str, int]:
    url = path.format(**values)
    row = {}
    for kind in TOKEN_KINDS:
        response = await rig.client.request(
            method, url, headers=headers_for(kind), **request_kwargs(spec)
        )
        await rig.container.ingestion.wait_idle()
        row[kind] = response.status_code
    return row


async def build_matrix(make_rig: RigFactory) -> list[dict[str, Any]]:
    probe = await make_rig()
    matrix = []
    for method, path, spec in operations(probe.app):
        rig = await make_rig()
        matrix.append(
            {
                "method": method,
                "path": path,
                "statuses": await statuses_for(rig, method, path, spec, PATH_VALUES),
            }
        )
        for variant_method, variant_path, suffix, overrides in VARIANTS:
            if (variant_method, variant_path) == (method, path):
                rig = await make_rig()
                values = {**PATH_VALUES, **overrides}
                matrix.append(
                    {
                        "method": method,
                        "path": path + suffix,
                        "statuses": await statuses_for(rig, method, path, spec, values),
                    }
                )
    return matrix


def load_golden() -> list[dict[str, Any]]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))["operations"]


async def test_the_route_and_role_matrix_matches_the_golden(make_rig: RigFactory) -> None:
    actual = await build_matrix(make_rig)
    if os.environ.get("RAG_REGEN_GOLDEN") == "1":
        GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {"token_kinds": list(TOKEN_KINDS), "operations": actual}
        GOLDEN_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    expected = load_golden()

    def operation_keys(rows: list[dict[str, Any]]) -> list[tuple[str, str]]:
        return [(r["method"], r["path"]) for r in rows if "#" not in r["path"]]

    assert operation_keys(actual) == operation_keys(expected), (
        "the set of API operations changed: add or remove golden rows deliberately"
    )
    for want, got in zip(expected, actual, strict=True):
        assert got["statuses"] == want["statuses"], f"{want['method']} {want['path']} changed"


def test_the_golden_covers_every_token_kind_and_records_both_outcomes() -> None:
    rows = load_golden()

    assert all(set(row["statuses"]) == set(TOKEN_KINDS) for row in rows)
    assert all(
        row["statuses"]["no_token"] in (401, 403)
        for row in rows
        if "health" not in row["path"] and "ready" not in row["path"]
    )
    assert any(200 <= s < 300 for row in rows for s in row["statuses"].values())
