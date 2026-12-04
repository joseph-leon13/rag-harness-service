"""document_policy: every branch of the replace / mutation / reclassify table, plus the gate
that keeps every repository mutation behind a policy guard."""

import ast
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from rag_harness_service.core.exceptions import (
    ClearanceExceededError,
    ConflictError,
    DeclassificationForbiddenError,
    DocumentNotFoundError,
    DocumentOwnershipError,
)
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.models.domain import DocumentInfo
from rag_harness_service.services import document_policy as policy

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


def info(classification: Classification, owner: str = "owner") -> DocumentInfo:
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
    )


def replace(identity, existing, new):
    return policy.check_replace(identity, existing, new, admin_role=ADMIN_ROLE)


def mutate(identity, existing):
    return policy.check_mutation(identity, existing, admin_role=ADMIN_ROLE)


def reclassify(identity, existing, new):
    return policy.check_reclassify(identity, existing, new, admin_role=ADMIN_ROLE)


# --- visible -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("classification", "expected"), [(PUB, True), (INT, True), (CONF, True), (RES, False)]
)
def test_visible_follows_clearance(classification, expected):
    assert policy.visible(OWNER, info(classification)) is expected


# --- check_replace -------------------------------------------------------------------------


def test_replace_of_absent_document_is_ok_for_anyone():
    replace(OTHER, None, PUB)


def test_replace_unreadable_is_a_409_even_for_admin_and_hides_the_level():
    for who in (OWNER, ADMIN, LOW_ADMIN):
        with pytest.raises(ConflictError) as raised:
            replace(who, info(RES, owner=who.user_id), RES)
        assert "restricted" not in str(raised.value).lower()
        assert raised.value.http_status == 409


def test_replace_by_non_owner_is_refused_before_the_declassification_check():
    with pytest.raises(DocumentOwnershipError) as raised:
        replace(OTHER, info(CONF), PUB)  # would also be a declassification
    assert raised.value.code == "DOCUMENT_OWNER_REQUIRED"
    assert raised.value.http_status == 403


def test_replace_by_non_owner_at_same_or_higher_level_is_still_refused():
    for new in (CONF, RES):
        with pytest.raises(DocumentOwnershipError):
            replace(OTHER, info(CONF), new)


def test_replace_by_owner_same_or_higher_level_is_ok():
    for new in (CONF, RES):
        replace(OWNER, info(CONF), new)


def test_replace_by_owner_lowering_needs_admin():
    with pytest.raises(DeclassificationForbiddenError):
        replace(OWNER, info(CONF), INT)


def test_replace_by_admin_non_owner_may_replace_and_lower():
    replace(ADMIN, info(CONF, owner="someone"), PUB)
    replace(ADMIN, info(CONF, owner="someone"), RES)


def test_admin_role_is_matched_by_the_configured_name():
    renamed = Identity("t", "boss", CONF, frozenset({"root"}))
    with pytest.raises(DocumentOwnershipError):
        replace(renamed, info(CONF, owner="x"), CONF)
    policy.check_replace(renamed, info(CONF, owner="x"), CONF, admin_role="root")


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


# --- gate: every repository mutation in src/ carries a guard -------------------------------

MUTATORS = {"upsert_document", "delete_document", "reclassify_document"}
SRC = Path(__file__).resolve().parents[2] / "src" / "rag_harness_service"


def _unguarded_calls() -> list[str]:
    offenders = []
    for path in SRC.rglob("*.py"):
        if "repositories" in path.relative_to(SRC).parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in MUTATORS
                and not any(keyword.arg == "guard" for keyword in node.keywords)
            ):
                offenders.append(f"{path.relative_to(SRC)}:{node.lineno} {node.func.attr}")
    return offenders


def test_gate_every_mutation_call_outside_repositories_passes_a_guard():
    assert _unguarded_calls() == []


def test_gate_scanner_finds_calls_and_flags_a_missing_guard(tmp_path, monkeypatch):
    # The scanner must actually see the real call sites, and must flag an unguarded one.
    seen = {
        node.func.attr
        for path in SRC.rglob("*.py")
        if "repositories" not in path.relative_to(SRC).parts
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in MUTATORS
    }
    assert seen == MUTATORS
    bad = tmp_path / "pkg" / "bad.py"
    bad.parent.mkdir()
    bad.write_text("async def f(v):\n    await v.delete_document('t', 'd')\n")
    monkeypatch.setattr(sys.modules[__name__], "SRC", tmp_path)
    assert _unguarded_calls() == ["pkg/bad.py:2 delete_document"]
