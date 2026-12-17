"""document_policy: every branch of the replace / mutation / reclassify table, plus the gate
that keeps every repository mutation behind a policy guard."""

import ast
from datetime import UTC, datetime
from pathlib import Path

import pytest

from rag_harness_service.authz.engine import PolicyEngine
from rag_harness_service.authz.loader import load_policy
from rag_harness_service.authz.predicate import DocAttributes
from rag_harness_service.core.exceptions import (
    ClearanceExceededError,
    ConflictError,
    DeclassificationForbiddenError,
    DocumentNotFoundError,
    DocumentOwnershipError,
    unavailable,
)
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.models.domain import DocumentInfo
from rag_harness_service.services import document_policy as policy
from tests.authzhelpers import default_engine

PUB, INT, CONF, RES = (
    Classification.PUBLIC,
    Classification.INTERNAL,
    Classification.CONFIDENTIAL,
    Classification.RESTRICTED,
)
ADMIN_ROLE = "admin"
OWNER = Identity("t", "owner", CONF)
OTHER = Identity("t", "other", CONF)
ADMIN = Identity("t", "boss", CONF, frozenset({ADMIN_ROLE}))
LOW_ADMIN = Identity("t", "lowboss", INT, frozenset({ADMIN_ROLE}))
LOW_OWNER = Identity("t", "owner", INT)  # owner, but clearance below the document


def info(
    classification: Classification,
    owner: str = "owner",
    *,
    department: str | None = None,
    region: str | None = None,
    tags: frozenset[str] = frozenset(),
) -> DocumentInfo:
    now = datetime.now(UTC)
    return DocumentInfo(
        tenant_id="t",
        doc_id="d",
        owner_user_id=owner,
        classification=classification,
        source_name="d.txt",
        embedding_model="m",
        embedding_dim=3,
        chunk_count=1,
        created_at=now,
        updated_at=now,
        department=department,
        region=region,
        tags=tags,
    )


def replace(identity, existing, new, engine: PolicyEngine | None = None):
    attributes = new if isinstance(new, DocAttributes) else DocAttributes(new)
    return policy.check_replace(engine or default_engine(), identity, existing, attributes)


def mutate(identity, existing):
    return policy.check_mutation(default_engine(), identity, existing)


def reclassify(identity, existing, new):
    return policy.check_reclassify(default_engine(), identity, existing, new)


# --- visible -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("classification", "expected"), [(PUB, True), (INT, True), (CONF, True), (RES, False)]
)
def test_visible_follows_clearance(classification, expected):
    assert policy.visible(default_engine(), OWNER, info(classification)) is expected


# --- check_replace -------------------------------------------------------------------------


def test_replace_of_absent_document_is_ok_for_anyone():
    replace(OTHER, None, PUB)


def test_replace_unreadable_is_a_409_even_for_admin_and_hides_the_level():
    for who in (OWNER, ADMIN, LOW_ADMIN):
        with pytest.raises(ConflictError) as raised:
            replace(who, info(RES, owner=who.user_id), who.clearance)
        assert "restricted" not in str(raised.value).lower()
        assert raised.value.http_status == 409


def test_replace_by_non_owner_is_refused_before_the_declassification_check():
    with pytest.raises(DocumentOwnershipError) as raised:
        replace(OTHER, info(CONF), PUB)  # would also be a declassification
    assert raised.value.code == "DOCUMENT_OWNER_REQUIRED"
    assert raised.value.http_status == 403


def test_replace_by_non_owner_at_the_same_level_is_still_refused():
    with pytest.raises(DocumentOwnershipError):
        replace(OTHER, info(CONF), CONF)


def test_replace_above_the_callers_clearance_is_refused_even_for_the_owner_and_admin():
    for who in (OWNER, ADMIN):
        with pytest.raises(ClearanceExceededError):
            replace(who, info(CONF, owner=who.user_id), RES)


def test_replace_by_owner_at_the_same_level_is_ok():
    replace(OWNER, info(CONF), CONF)


def test_replace_by_owner_lowering_needs_admin():
    with pytest.raises(DeclassificationForbiddenError):
        replace(OWNER, info(CONF), INT)


def test_replace_by_admin_non_owner_may_replace_and_lower():
    replace(ADMIN, info(CONF, owner="someone"), PUB)
    replace(ADMIN, info(CONF, owner="someone"), CONF)


def test_admin_role_is_matched_by_the_configured_name():
    renamed = Identity("t", "boss", CONF, frozenset({"root"}))
    with pytest.raises(DocumentOwnershipError):
        replace(renamed, info(CONF, owner="x"), CONF)
    root_engine = PolicyEngine(load_policy("builtin:default", admin_role="root"))
    replace(renamed, info(CONF, owner="x"), CONF, root_engine)
    with pytest.raises(DocumentOwnershipError):
        replace(ADMIN, info(CONF, owner="x"), CONF, root_engine)  # "admin" is no longer the claim


# --- check_mutation ------------------------------------------------------------------------


def test_mutation_unreadable_is_not_found_with_no_level_in_the_message():
    for who in (Identity("t", "owner", INT), LOW_ADMIN):
        with pytest.raises(DocumentNotFoundError) as raised:
            mutate(who, info(RES, owner=who.user_id))
        assert "restricted" not in str(raised.value).lower()


def test_mutation_by_non_owner_is_refused():
    with pytest.raises(DocumentOwnershipError):
        mutate(OTHER, info(INT))


def test_mutation_by_owner_or_admin_is_ok():
    mutate(OWNER, info(INT))
    mutate(ADMIN, info(INT, owner="someone"))


def test_unreadable_wins_over_non_owner_so_no_existence_leak():
    with pytest.raises(DocumentNotFoundError):
        mutate(Identity("t", "other", INT), info(RES, owner="owner"))


# --- check_reclassify ----------------------------------------------------------------------


def test_reclassify_inherits_the_mutation_rules():
    with pytest.raises(DocumentNotFoundError):
        reclassify(LOW_OWNER, info(RES), INT)
    with pytest.raises(DocumentOwnershipError):
        reclassify(OTHER, info(INT), CONF)


def test_reclassify_above_clearance_is_refused_and_names_only_the_requested_level():
    with pytest.raises(ClearanceExceededError) as raised:
        reclassify(OWNER, info(INT), RES)
    assert raised.value.details == {"classification": "restricted"}


def test_reclassify_up_within_clearance_is_ok_for_owner():
    reclassify(OWNER, info(INT), CONF)


def test_reclassify_to_same_level_is_ok_for_owner():
    reclassify(OWNER, info(INT), INT)


def test_reclassify_lowering_needs_admin():
    with pytest.raises(DeclassificationForbiddenError):
        reclassify(OWNER, info(CONF), INT)
    reclassify(ADMIN, info(CONF, owner="someone"), PUB)


def test_admin_cannot_raise_above_their_own_clearance():
    with pytest.raises(ClearanceExceededError):
        reclassify(ADMIN, info(INT, owner="someone"), RES)


# --- attribute non-escalation and widening, across the four dimensions ------------------------

HELD = {
    "departments": frozenset({"finance"}),
    "regions": frozenset({"eu"}),
    "tags": frozenset({"legal-hold"}),
}
SCOPED_OWNER = Identity("t", "owner", CONF, **HELD)
SCOPED_ADMIN = Identity("t", "boss", CONF, frozenset({ADMIN_ROLE}), **HELD)
SCOPED = DocAttributes(CONF, "finance", "eu", frozenset({"legal-hold"}))


def scoped_info() -> DocumentInfo:
    return info(CONF, department="finance", region="eu", tags=frozenset({"legal-hold"}))


@pytest.mark.parametrize(
    ("dimension", "new"),
    [
        ("classification", DocAttributes(RES, "finance", "eu", frozenset({"legal-hold"}))),
        ("department", DocAttributes(CONF, "hr", "eu", frozenset({"legal-hold"}))),
        ("region", DocAttributes(CONF, "finance", "us", frozenset({"legal-hold"}))),
        ("tag", DocAttributes(CONF, "finance", "eu", frozenset({"legal-hold", "hr-only"}))),
    ],
)
def test_a_caller_may_not_write_a_document_it_could_not_read(dimension, new):
    """Non-escalation: the new attributes must be readable by the writer, on every dimension, for a
    new document and for a replace, admin included."""
    for who in (SCOPED_OWNER, SCOPED_ADMIN):
        with pytest.raises(ClearanceExceededError):
            replace(who, None, new)
        with pytest.raises(ClearanceExceededError):
            replace(who, scoped_info(), new)


@pytest.mark.parametrize(
    ("dimension", "new"),
    [
        ("classification", DocAttributes(INT, "finance", "eu", frozenset({"legal-hold"}))),
        ("department", DocAttributes(CONF, None, "eu", frozenset({"legal-hold"}))),
        ("department-changed", DocAttributes(CONF, "finance-2", "eu", frozenset({"legal-hold"}))),
        ("region", DocAttributes(CONF, "finance", None, frozenset({"legal-hold"}))),
        ("tag", DocAttributes(CONF, "finance", "eu", frozenset())),
    ],
)
def test_widening_a_document_on_any_dimension_needs_the_widen_action(dimension, new):
    held = {
        "departments": HELD["departments"] | {"finance-2"},
        **{k: HELD[k] for k in ("regions", "tags")},
    }
    owner = Identity("t", "owner", CONF, **held)
    admin = Identity("t", "boss", CONF, frozenset({ADMIN_ROLE}), **held)
    with pytest.raises(DeclassificationForbiddenError):
        replace(owner, scoped_info(), new)
    replace(admin, scoped_info(), new)


def test_widening_through_reclassify_needs_the_widen_action_and_other_dimensions_are_untouched():
    existing = scoped_info()
    with pytest.raises(DeclassificationForbiddenError):
        policy.check_reclassify(default_engine(), SCOPED_OWNER, existing, INT)
    policy.check_reclassify(default_engine(), SCOPED_ADMIN, existing, INT)
    # raising the level is narrowing, but the owner must hold the clearance to read the result
    with pytest.raises(ClearanceExceededError):
        policy.check_reclassify(default_engine(), SCOPED_OWNER, existing, RES)


def test_an_unchanged_replace_by_the_owner_is_allowed():
    replace(SCOPED_OWNER, scoped_info(), SCOPED)


def test_narrowing_adds_a_restriction_and_needs_no_widen_action():
    unscoped = info(CONF)
    replace(SCOPED_OWNER, unscoped, DocAttributes(CONF, "finance", "eu", frozenset({"legal-hold"})))


def test_a_document_hidden_by_an_attribute_is_a_conflict_on_replace_and_not_found_on_mutation():
    outsider = Identity("t", "owner", CONF)  # same user, holds no department
    with pytest.raises(ConflictError):
        replace(outsider, scoped_info(), CONF)
    with pytest.raises(DocumentNotFoundError):
        mutate(outsider, scoped_info())


def test_the_hidden_and_the_missing_not_found_are_the_same_object_shape():
    with pytest.raises(DocumentNotFoundError) as hidden:
        mutate(Identity("t", "other", INT), info(RES, owner="owner"))
    missing = unavailable("document", "d")
    assert (hidden.value.code, hidden.value.message, hidden.value.details) == (
        missing.code,
        missing.message,
        missing.details,
    )


# --- gate: every repository mutation in src/ carries a guard built from the policy ------------

# `index_document` is the ingestion pipeline entry that ends in `upsert_document`: its callers are
# held to the same rule, so the forwarding inside the pipeline cannot become an unguarded path.
MUTATORS = {"upsert_document", "delete_document", "reclassify_document", "index_document"}
SRC = Path(__file__).resolve().parents[2] / "src" / "rag_harness_service"
# The functions a guard may call: they are the policy (document_policy.check_*, or the ingestion
# service's own wrapper of check_replace). The policy engine must be the first argument.
GUARD_FUNCTIONS = {"check_replace", "check_mutation", "check_reclassify", "_check_replace_allowed"}
ENGINE_NAMES = {"_policy", "policy", "engine"}


def _calls_the_policy(guard: ast.expr) -> bool:
    for node in ast.walk(guard):
        if not isinstance(node, ast.Call):
            continue
        name = (
            node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        )
        if name not in GUARD_FUNCTIONS:
            continue
        if name == "_check_replace_allowed":  # the service method already binds its own engine
            return True
        first = node.args[0] if node.args else None
        engine = first.attr if isinstance(first, ast.Attribute) else getattr(first, "id", "")
        if engine in ENGINE_NAMES:
            return True
    return False


# Files outside the policy whose guard is not a document policy, each with its reason. A row whose
# file has no such call fails (stale), so the list cannot outlive its use.
NON_POLICY_GUARDS = {
    "evals/runner.py": "the offline eval runner only touches its own eval tenants",
    "pipelines/ingestion/indexing.py": "forwards the guard its caller passed (callers are checked)",
}


def _called(node: ast.AST) -> str:
    """The name a call goes through: `repo.delete_document(...)` or `index_document(...)`."""
    if not isinstance(node, ast.Call):
        return ""
    func = node.func
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")


def unguarded_calls(root: Path, non_policy_guards: dict[str, str] = NON_POLICY_GUARDS) -> list[str]:
    offenders = []
    used = set()
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        if "repositories" in path.relative_to(root).parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if _called(node) not in MUTATORS:
                continue
            guards = [k.value for k in node.keywords if k.arg == "guard"]
            if guards and _calls_the_policy(guards[0]):
                continue
            if guards and relative in non_policy_guards:
                used.add(relative)
                continue
            offenders.append(f"{relative}:{node.lineno} {_called(node)}")
    offenders += [f"{row}: stale allowlist row" for row in sorted(set(non_policy_guards) - used)]
    return offenders


def test_gate_every_mutation_call_outside_repositories_passes_a_policy_guard():
    assert unguarded_calls(SRC) == []


def test_gate_flags_a_guard_that_is_not_the_policy_in_a_file_that_is_not_allowlisted(tmp_path):
    (tmp_path / "svc.py").write_text(
        "async def f(v):\n    await v.delete_document(t, d, guard=lambda e: None)\n"
    )
    assert unguarded_calls(tmp_path, {}) == ["svc.py:2 delete_document"]
    assert unguarded_calls(tmp_path, {"svc.py": "why"}) == []
    assert unguarded_calls(tmp_path, {"svc.py": "why", "gone.py": "why"}) == [
        "gone.py: stale allowlist row"
    ]


def test_gate_scanner_sees_every_mutator_in_the_real_tree():
    seen = {
        _called(node)
        for path in SRC.rglob("*.py")
        if "repositories" not in path.relative_to(SRC).parts
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if _called(node) in MUTATORS
    }
    assert seen == MUTATORS


@pytest.mark.parametrize(
    ("source", "flagged"),
    [
        ("await v.delete_document('t', 'd')", True),  # no guard
        ("await index_document(settings=s, vectors=v)", True),  # the pipeline entry, no guard
        (
            "await index_document(vectors=v, guard=lambda e: check_replace(self._policy, i, e, a))",
            False,
        ),
        ("await v.delete_document('t', 'd', guard=None)", True),
        (
            "await v.delete_document('t', 'd', guard=lambda e: None)",
            True,
        ),  # a guard, not the policy
        ("await v.delete_document('t', 'd', guard=lambda e: check_mutation(other, i, e))", True),
        (
            "await v.delete_document('t', 'd', guard=lambda e: check_mutation(self._policy, i, e))",
            False,
        ),
        (
            "await v.upsert_document(t, d, c, guard=lambda e: self._check_replace_allowed(i, e))",
            False,
        ),
        (
            "await v.reclassify_document(t, d, c, guard=lambda e: dp.check_mutation(policy, i, e))",
            False,
        ),
    ],
)
def test_gate_flags_a_missing_or_non_policy_guard_in_a_tmp_tree(tmp_path, source, flagged):
    bad = tmp_path / "pkg" / "svc.py"
    bad.parent.mkdir()
    bad.write_text(f"async def f(v):\n    {source}\n")
    assert bool(unguarded_calls(tmp_path, {})) is flagged
