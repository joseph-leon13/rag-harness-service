"""The policy engine: actions from roles, visibility from clearance and attributes, never mixed."""

from itertools import product

import pytest

from rag_harness_service.authz.actions import Action
from rag_harness_service.authz.engine import PolicyEngine
from rag_harness_service.authz.loader import load_policy
from rag_harness_service.authz.predicate import DocAttributes
from rag_harness_service.core.exceptions import (
    AuthorizationError,
    DocumentNotFoundError,
    JobNotFoundError,
    ThreadNotFoundError,
    ThreadStaleError,
    unavailable,
)
from rag_harness_service.core.security.identity import Classification, Identity


@pytest.fixture(scope="module")
def engine() -> PolicyEngine:
    return PolicyEngine(load_policy("builtin:default"))


def who(*roles: str, **attributes) -> Identity:
    return Identity(
        tenant_id="t",
        user_id="u",
        clearance=attributes.pop("clearance", Classification.INTERNAL),
        roles=frozenset(roles),
        **attributes,
    )


READER = {
    Action.RAG_QUERY,
    Action.RAG_RESUME,
    Action.RAG_REWIND,
    Action.RAG_CHECKPOINTS,
    Action.DOCUMENT_READ,
    Action.FEEDBACK_SUBMIT,
    Action.FLAGS_READ,
}
EDITOR = READER | {
    Action.INGEST_SUBMIT,
    Action.INGEST_STATUS,
    Action.DOCUMENT_UPDATE,
    Action.DOCUMENT_DELETE,
}
ADMIN = EDITOR | {
    Action.FEEDBACK_REVIEW_LIST,
    Action.FEEDBACK_REVIEW_DECIDE,
    Action.EVAL_RUN,
    Action.DOCUMENT_OVERRIDE_OWNER,
    Action.DOCUMENT_WIDEN,
}
MATRIX = {
    "reader": READER,
    "editor": EDITOR,
    "auditor": READER | {Action.FEEDBACK_REVIEW_LIST},
    "admin": ADMIN,
    "platform_admin": {Action.FLAGS_READ, Action.FLAGS_WRITE},
}


@pytest.mark.parametrize("role", MATRIX)
def test_each_role_holds_exactly_its_actions(engine: PolicyEngine, role: str) -> None:
    held = {a for a in Action if engine.allows(who(role), a)}
    assert held == MATRIX[role]


@pytest.mark.parametrize("roles", [(), ("not-a-real-role",), ("Admin",), ("",)])
def test_a_token_with_no_recognised_role_is_an_editor(
    engine: PolicyEngine, roles: tuple[str, ...]
) -> None:
    assert {a for a in Action if engine.allows(who(*roles), a)} == EDITOR


def test_a_recognised_role_replaces_the_default(engine: PolicyEngine) -> None:
    assert not engine.allows(who("reader", "not-a-real-role"), Action.INGEST_SUBMIT)


def test_roles_union(engine: PolicyEngine) -> None:
    held = {a for a in Action if engine.allows(who("auditor", "platform_admin"), a)}
    assert held == MATRIX["auditor"] | MATRIX["platform_admin"]


def test_a_tenant_admin_cannot_write_flags_but_a_platform_admin_can(engine: PolicyEngine) -> None:
    assert not engine.allows(who("admin"), Action.FLAGS_WRITE)
    assert engine.allows(who("platform_admin"), Action.FLAGS_WRITE)


def test_the_admin_claim_name_follows_the_setting() -> None:
    renamed = PolicyEngine(load_policy("builtin:default", admin_role="boss"))
    assert renamed.allows(who("boss"), Action.EVAL_RUN)
    assert not renamed.allows(who("admin"), Action.EVAL_RUN)  # now unrecognised: an editor


def test_require_raises_a_403_and_passes_silently_when_granted(engine: PolicyEngine) -> None:
    engine.require(who("admin"), Action.EVAL_RUN)
    with pytest.raises(AuthorizationError) as excinfo:
        engine.require(who("reader"), Action.INGEST_SUBMIT)
    assert excinfo.value.http_status == 403


ATTRIBUTES = [
    {},
    {"departments": frozenset({"a"})},
    {"regions": frozenset({"x", "y"})},
    {"tags": frozenset({"hr-only"})},
    {
        "departments": frozenset({"a"}),
        "regions": frozenset({"x"}),
        "tags": frozenset({"legal-hold"}),
    },
]


@pytest.mark.parametrize("attributes", ATTRIBUTES)
@pytest.mark.parametrize("clearance", list(Classification))
def test_roles_never_change_visibility(
    engine: PolicyEngine, clearance: Classification, attributes: dict
) -> None:
    baseline = engine.scope_for(who(clearance=clearance, **attributes))
    for roles in [("admin",), ("platform_admin",), ("reader",), ("admin", "editor", "auditor")]:
        scope = engine.scope_for(who(*roles, clearance=clearance, **attributes))
        assert scope == baseline
        assert scope.sql("d") == baseline.sql("d")


def test_an_admin_does_not_read_above_its_clearance_or_outside_its_departments(
    engine: PolicyEngine,
) -> None:
    admin = who("admin", clearance=Classification.PUBLIC, departments=frozenset({"a"}))
    scope = engine.scope_for(admin)
    assert not scope.allows(DocAttributes(Classification.RESTRICTED))
    assert not scope.allows(DocAttributes(Classification.PUBLIC, department="b"))
    assert scope.allows(DocAttributes(Classification.PUBLIC, department="a"))


def test_the_scope_carries_the_callers_tenant(engine: PolicyEngine) -> None:
    other = Identity(tenant_id="other", user_id="u", clearance=Classification.PUBLIC)
    assert engine.scope_for(other).tenant_id == "other"
    assert engine.scope_for(other) != engine.scope_for(who(clearance=Classification.PUBLIC))


def test_a_gate_tag_the_caller_holds_is_not_denied(engine: PolicyEngine) -> None:
    held = engine.scope_for(who(tags=frozenset({"hr-only"}))).sql("d")
    assert held.params["scope_denied_tags"] == ["legal-hold"]


def test_non_gate_tags_are_labels_with_no_effect(engine: PolicyEngine) -> None:
    scope = engine.scope_for(who())
    assert scope.allows(DocAttributes(Classification.PUBLIC, tags=frozenset({"project-x"})))
    assert not scope.allows(DocAttributes(Classification.PUBLIC, tags=frozenset({"hr-only"})))


# --- widens -------------------------------------------------------------------------------------

LEVELS = list(Classification)
DEPARTMENTS = (None, "a", "b")
REGIONS = (None, "x", "y")
TAG_SETS = [
    frozenset(),
    frozenset({"hr-only"}),
    frozenset({"legal-hold"}),
    frozenset({"hr-only", "legal-hold"}),
    frozenset({"label"}),
]


def every_document() -> list[DocAttributes]:
    return [
        DocAttributes(c, department=d, region=r, tags=t)
        for c, d, r, t in product(LEVELS, DEPARTMENTS, REGIONS, TAG_SETS)
    ]


def every_principal() -> list[Identity]:
    def sets(items: tuple[str, ...]) -> list[frozenset[str]]:
        return [frozenset(s) for s in ([], *[[i] for i in items], list(items))]

    return [
        who(clearance=c, departments=d, regions=r, tags=t)
        for c, d, r, t in product(
            LEVELS, sets(("a", "b")), sets(("x", "y")), sets(("hr-only", "legal-hold"))
        )
    ]


def test_widens_means_someone_new_could_read_the_document(engine: PolicyEngine) -> None:
    """Checked against the definition itself: widening iff some principal who cannot read the old
    attributes can read the new ones. Every old/new pair, every principal."""
    scopes = [engine.scope_for(p) for p in every_principal()]
    documents = every_document()
    wrong = []
    for old in documents:
        readers_of_old = [s.allows(old) for s in scopes]
        for new in documents:
            expected = any(
                s.allows(new) and not before
                for s, before in zip(scopes, readers_of_old, strict=True)
            )
            if engine.widens(old, new) is not expected:
                wrong.append((old, new))
    assert wrong == []


def test_widens_spot_checks(engine: PolicyEngine) -> None:
    base = DocAttributes(Classification.CONFIDENTIAL, department="a", tags=frozenset({"hr-only"}))
    assert engine.widens(
        base, DocAttributes(Classification.INTERNAL, department="a", tags=base.tags)
    )
    assert engine.widens(base, DocAttributes(Classification.CONFIDENTIAL, tags=base.tags))
    assert engine.widens(base, DocAttributes(Classification.CONFIDENTIAL, department="a"))
    assert not engine.widens(base, base)
    assert not engine.widens(
        base, DocAttributes(Classification.RESTRICTED, department="a", tags=base.tags)
    )
    assert not engine.widens(
        DocAttributes(Classification.PUBLIC),
        DocAttributes(Classification.PUBLIC, department="a", region="x"),
    )


# --- the not-found constructor ------------------------------------------------------------------


def test_unavailable_builds_the_not_found_errors_the_api_uses_today() -> None:
    document = unavailable("document", "d1")
    assert isinstance(document, DocumentNotFoundError)
    assert (document.message, document.details) == ("document not found", {"doc_id": "d1"})
    job = unavailable("job", "j1")
    assert isinstance(job, JobNotFoundError)
    assert job.details == {"job_id": "j1"}
    thread = unavailable("thread", "th")
    assert isinstance(thread, ThreadNotFoundError)
    assert thread.details == {}


def test_unavailable_refuses_an_unknown_kind() -> None:
    with pytest.raises(ValueError, match="unknown resource kind"):
        unavailable("planet", "x")


def test_the_stale_thread_error_is_a_409() -> None:
    assert (ThreadStaleError.code, ThreadStaleError.http_status) == ("THREAD_STALE", 409)


def test_the_container_carries_the_configured_policy_and_an_unknown_one_stops_startup() -> None:
    from rag_harness_service.container import build_container
    from rag_harness_service.core.exceptions import ConfigurationError
    from tests.fakes import FakeModelProvider, make_settings

    container = build_container(make_settings(), model_provider=FakeModelProvider())
    assert isinstance(container.policy, PolicyEngine)
    with pytest.raises(ConfigurationError):
        build_container(
            make_settings(authz_policy="builtin:no_such_policy"),
            model_provider=FakeModelProvider(),
        )
