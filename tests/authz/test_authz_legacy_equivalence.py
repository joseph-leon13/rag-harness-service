"""A frozen copy of the original visibility comparison, checked against the production code.

The original rule is: a document is readable when it belongs to the caller's tenant and its
classification rank is at or below the caller's clearance rank. `legacy_allows` below is a
test-local copy of that rule, deliberately NOT importing it from production. A later policy engine
will be compared against this copy, so the copy must keep working after the original comparison
(the former `Identity.can_access`, `document_policy.visible`, the verify stage) is deleted: do not
rewrite it in terms of those functions, and do not "simplify" it.

Until then this module also proves that the copy and the three production forms agree for every
clearance x classification and for the same and another tenant.
"""

from datetime import UTC, datetime
from itertools import product

import pytest

from rag_harness_service.authz.predicate import DocAttributes
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.models.domain import ChunkRecord, DocumentInfo
from rag_harness_service.retrieval.config import RetrievalConfig
from rag_harness_service.retrieval.contracts import Candidate, RetrievalRequest
from rag_harness_service.retrieval.stages.filtering import PermissionFilter
from rag_harness_service.services.document_policy import visible
from tests.authzhelpers import default_engine, readable_classifications, scope_allowing

LEVELS_LOW_TO_HIGH = ("public", "internal", "confidential", "restricted")
CALLER_TENANT = "tenant-a"
OTHER_TENANT = "tenant-b"
NOW = datetime(2026, 1, 1, tzinfo=UTC)


def legacy_allows(
    *,
    caller_tenant: str,
    caller_clearance: str,
    doc_tenant: str,
    doc_classification: str,
) -> bool:
    """The original rule on plain strings: same tenant and classification at or below clearance."""
    if doc_tenant != caller_tenant:
        return False
    return LEVELS_LOW_TO_HIGH.index(doc_classification) <= LEVELS_LOW_TO_HIGH.index(
        caller_clearance
    )


CASES = list(product(LEVELS_LOW_TO_HIGH, LEVELS_LOW_TO_HIGH, (CALLER_TENANT, OTHER_TENANT)))
CASE_IDS = [f"clr={c}-doc={d}-{'same' if t == CALLER_TENANT else 'other'}" for c, d, t in CASES]


def test_the_level_ladder_matches_the_production_enum() -> None:
    assert tuple(level.value for level in Classification) == LEVELS_LOW_TO_HIGH


def test_the_legacy_copy_has_the_expected_shape() -> None:
    allowed = [
        (clearance, classification)
        for clearance, classification in product(LEVELS_LOW_TO_HIGH, repeat=2)
        if legacy_allows(
            caller_tenant=CALLER_TENANT,
            caller_clearance=clearance,
            doc_tenant=CALLER_TENANT,
            doc_classification=classification,
        )
    ]
    assert len(allowed) == 10  # the lower triangle of a 4 x 4 grid, diagonal included
    assert all(
        not legacy_allows(
            caller_tenant=CALLER_TENANT,
            caller_clearance=clearance,
            doc_tenant=OTHER_TENANT,
            doc_classification=classification,
        )
        for clearance, classification in product(LEVELS_LOW_TO_HIGH, repeat=2)
    )


def _identity(clearance: str) -> Identity:
    return Identity(tenant_id=CALLER_TENANT, user_id="caller", clearance=Classification(clearance))


def _document(tenant: str, classification: str) -> DocumentInfo:
    return DocumentInfo(
        tenant_id=tenant,
        doc_id="d",
        owner_user_id="someone",
        classification=Classification(classification),
        source_name="s",
        embedding_model="m",
        embedding_dim=2,
        chunk_count=1,
        created_at=NOW,
        updated_at=NOW,
    )


def _candidate(tenant: str, classification: str) -> Candidate:
    chunk = ChunkRecord(
        tenant_id=tenant,
        doc_id="d",
        chunk_id="d#00000",
        text="t",
        embedding=(1.0, 0.0),
        classification=Classification(classification),
        embedding_model="m",
    )
    return Candidate(chunk=chunk, dense_score=1.0, leg_ranks={"dense": 1}, leg_scores={})


@pytest.mark.parametrize(("clearance", "classification", "tenant"), CASES, ids=CASE_IDS)
def test_scope_agrees_with_the_legacy_copy_on_classification(
    clearance: str, classification: str, tenant: str
) -> None:
    expected = legacy_allows(
        caller_tenant=CALLER_TENANT,
        caller_clearance=clearance,
        doc_tenant=CALLER_TENANT,  # a scope compares classification only
        doc_classification=classification,
    )
    scope = default_engine().scope_for(_identity(clearance))
    assert scope.allows(DocAttributes(Classification(classification))) is expected


SAME_TENANT_CASES = [case for case in CASES if case[2] == CALLER_TENANT]


@pytest.mark.parametrize(
    ("clearance", "classification", "tenant"),
    SAME_TENANT_CASES,
    ids=[f"clr={c}-doc={d}" for c, d, _ in SAME_TENANT_CASES],
)
def test_document_visible_agrees_with_the_legacy_copy(
    clearance: str, classification: str, tenant: str
) -> None:
    """`visible` compares classification only: tenant is scoped by the repository, so a document
    row of another tenant is never offered to it. Same-tenant rows must agree exactly."""
    expected = legacy_allows(
        caller_tenant=CALLER_TENANT,
        caller_clearance=clearance,
        doc_tenant=tenant,
        doc_classification=classification,
    )
    assert (
        visible(default_engine(), _identity(clearance), _document(tenant, classification))
        is expected
    )


@pytest.mark.parametrize(("clearance", "classification", "tenant"), CASES, ids=CASE_IDS)
def test_verify_stage_agrees_with_the_legacy_copy_on_tenant_and_classification(
    clearance: str, classification: str, tenant: str
) -> None:
    identity = _identity(clearance)
    request = RetrievalRequest(
        tenant_id=identity.tenant_id,
        scope=scope_allowing(identity.tenant_id, readable_classifications(identity)),
        question="q",
        top_k=5,
        config=RetrievalConfig(),
    )
    result = PermissionFilter().apply(request, [_candidate(tenant, classification)])
    expected = legacy_allows(
        caller_tenant=CALLER_TENANT,
        caller_clearance=clearance,
        doc_tenant=tenant,
        doc_classification=classification,
    )
    assert (len(result.kept) == 1) is expected
    if not expected:
        assert result.dropped == {"tenant" if tenant != CALLER_TENANT else "classification": 1}
