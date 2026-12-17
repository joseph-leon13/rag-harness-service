"""Role matrix over HTTP: each operation's required action, and what each role may do with it.

`ROUTE_ACTIONS` is the golden: every OpenAPI operation and the action it must demand. It must cover
exactly the operations the app serves (a new route without a row fails), and the status each role
gets must follow the policy: 403 exactly when the role's actions lack the route's action.
"""

import pytest

from rag_harness_service.authz.actions import Action, ActionScope
from rag_harness_service.authz.engine import PolicyEngine
from rag_harness_service.authz.loader import load_policy
from rag_harness_service.core.security.identity import Classification, Identity
from tests.api.apihelpers import ApiRig
from tests.api.conftest import RigFactory
from tests.api.conftest import make_rig as make_rig  # reuse the API rig fixture as-is
from tests.authz.test_authz_golden_routes import PATH_VALUES, operations, request_kwargs
from tests.fakes import auth_header

P = "/api/v1"
ROUTE_ACTIONS: dict[tuple[str, str], Action] = {
    ("POST", f"{P}/rag/query"): Action.RAG_QUERY,
    ("POST", f"{P}/rag/query/stream"): Action.RAG_QUERY,
    ("POST", f"{P}/rag/threads/{{thread_id}}/resume"): Action.RAG_RESUME,
    ("POST", f"{P}/rag/threads/{{thread_id}}/rewind"): Action.RAG_REWIND,
    ("GET", f"{P}/rag/threads/{{thread_id}}/checkpoints"): Action.RAG_CHECKPOINTS,
    ("POST", f"{P}/rag/ingest"): Action.INGEST_SUBMIT,
    ("GET", f"{P}/rag/ingest/{{job_id}}"): Action.INGEST_STATUS,
    ("GET", f"{P}/rag/documents/{{doc_id}}"): Action.DOCUMENT_READ,
    ("PATCH", f"{P}/rag/documents/{{doc_id}}"): Action.DOCUMENT_UPDATE,
    ("DELETE", f"{P}/rag/documents/{{doc_id}}"): Action.DOCUMENT_DELETE,
    ("POST", f"{P}/feedback"): Action.FEEDBACK_SUBMIT,
    ("GET", f"{P}/feedback/candidates"): Action.FEEDBACK_REVIEW_LIST,
    ("POST", f"{P}/feedback/candidates/{{feedback_id}}/review"): Action.FEEDBACK_REVIEW_DECIDE,
    ("POST", f"{P}/evals/run"): Action.EVAL_RUN,
    ("GET", f"{P}/flags"): Action.FLAGS_READ,
    ("PUT", f"{P}/flags/{{name}}"): Action.FLAGS_WRITE,
}
ROLES = ("reader", "editor", "auditor", "admin", "platform_admin", "none")
# (role, operation) pairs the route lets through but a service still refuses with its own 403:
# the review service checks the admin claim itself, so an auditor is refused after the route
# allows it. The services' own migration to the engine removes this entry.
SERVICE_REFUSALS = {("auditor", ("GET", f"{P}/feedback/candidates"))}

ENGINE = PolicyEngine(load_policy("builtin:default"))


def identity_for(role: str) -> Identity:
    roles = frozenset() if role == "none" else frozenset({role})
    return Identity("tenant-a", "user-1", Classification.INTERNAL, roles)


def token_for(role: str) -> dict[str, str]:
    return auth_header(roles=[] if role == "none" else [role])


def test_the_golden_names_exactly_the_operations_the_app_serves(rig: ApiRig) -> None:
    served = {(m, p) for m, p, spec in operations(rig.app) if spec.get("security")}

    assert served == set(ROUTE_ACTIONS)


@pytest.mark.parametrize("role", ROLES)
async def test_each_role_is_refused_exactly_where_its_actions_lack_the_route_action(
    make_rig: RigFactory, role: str
) -> None:
    rig = await make_rig()
    specs = {(m, p): spec for m, p, spec in operations(rig.app)}
    wrong = {}
    for (method, path), action in ROUTE_ACTIONS.items():
        response = await rig.client.request(
            method,
            path.format(**PATH_VALUES),
            headers=token_for(role),
            **request_kwargs(specs[(method, path)]),
        )
        await rig.container.ingestion.wait_idle()
        refused = response.status_code == 403
        expected = not ENGINE.allows(identity_for(role), action) or (
            (role, (method, path)) in SERVICE_REFUSALS
        )
        if refused != expected:
            wrong[f"{method} {path}"] = response.status_code

    assert wrong == {}


async def test_a_refused_action_is_a_403_forbidden_envelope(rig: ApiRig) -> None:
    response = await rig.client.post(
        f"{P}/evals/run",
        headers=auth_header(roles=["reader"]),
        json={"samples": [{"question": "q"}], "mode": "retrieval_only"},
    )

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "FORBIDDEN"


async def test_a_reader_cannot_ingest_or_mutate_but_can_read(rig: ApiRig) -> None:
    reader = auth_header(roles=["reader"])
    upload = await rig.ingest(b"reader upload", headers=reader)

    assert upload.status_code == 403
    assert (await rig.client.delete(f"{P}/rag/documents/d", headers=reader)).status_code == 403
    assert (await rig.client.get(f"{P}/rag/documents/missing", headers=reader)).status_code == 404


async def test_a_roleless_token_is_an_editor_over_http(rig: ApiRig) -> None:
    upload = await rig.ingest(b"ordinary upload")

    assert upload.status_code == 202


async def test_a_platform_admin_is_an_operator_not_a_tenant_user(rig: ApiRig) -> None:
    operator = auth_header(roles=["platform_admin"])
    query = await rig.client.post(f"{P}/rag/query", headers=operator, json={"question": "q"})
    ingest = await rig.ingest(b"operator upload", headers=operator)

    assert query.status_code == 403
    assert ingest.status_code == 403


# --- policy-level invariants ---------------------------------------------------------------


def test_only_platform_admin_holds_flags_write() -> None:
    holders = {
        role
        for role in ROLES
        if role != "none" and ENGINE.allows(identity_for(role), Action.FLAGS_WRITE)
    }
    assert holders == {"platform_admin"}
    assert not ENGINE.allows(identity_for("none"), Action.FLAGS_WRITE)


def test_platform_scope_actions_are_held_only_by_platform_roles() -> None:
    platform = {a for a in Action if a.scope is ActionScope.PLATFORM}
    for role in ("reader", "editor", "auditor", "admin", "none"):
        assert not any(ENGINE.allows(identity_for(role), a) for a in platform)


def test_admin_keeps_every_tenant_power_it_had() -> None:
    tenant_actions = {a for a in Action if a.scope is ActionScope.TENANT}

    assert all(ENGINE.allows(identity_for("admin"), a) for a in tenant_actions)


def test_every_action_has_a_route_or_is_a_conditional_service_power() -> None:
    conditional = {Action.DOCUMENT_OVERRIDE_OWNER, Action.DOCUMENT_WIDEN}
    assert set(ROUTE_ACTIONS.values()) | conditional == set(Action)
