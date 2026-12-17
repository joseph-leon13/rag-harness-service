"""The compiled visibility predicate against an independent oracle.

The Python evaluator and the SQL emitter are generated from one tree, so they could share a bug.
The oracle below is a THIRD implementation, written straight from the stated semantics (a loop over
the policy's rules, no tree), and the exhaustive universe is compared with it:
4 clearances x 4 departments x 3 regions x 8 tag subsets of documents against the 512 principals.
"""

from itertools import chain, combinations, product
from pathlib import Path

import pytest

from rag_harness_service.authz.engine import PolicyEngine
from rag_harness_service.authz.loader import load_policy
from rag_harness_service.authz.predicate import (
    All,
    ClassificationIn,
    DocAttributes,
    ScopeMatch,
    TagsDisjoint,
)
from rag_harness_service.core.security.identity import Classification, Identity
from tests.authz.test_authz_legacy_equivalence import legacy_allows

LEVELS = ("public", "internal", "confidential", "restricted")
GATES = ("g1", "g2")
POLICY = """
version: 1
default_roles: [reader]
roles:
  reader: {actions: [rag.query]}
rules:
  - {id: clearance, kind: classification_ceiling}
  - {id: department, kind: attribute_scope, document: department, principal: departments}
  - {id: region, kind: attribute_scope, document: region, principal: regions}
  - {id: gates, kind: tag_gate, gates: [g1, g2], principal: tags}
"""


def subsets(items: tuple[str, ...]) -> list[frozenset[str]]:
    return [
        frozenset(combo)
        for combo in chain.from_iterable(combinations(items, n) for n in range(len(items) + 1))
    ]


@pytest.fixture(scope="module")
def engine(tmp_path_factory: pytest.TempPathFactory) -> PolicyEngine:
    path: Path = tmp_path_factory.mktemp("policy") / "p.yaml"
    path.write_text(POLICY, encoding="utf-8")
    return PolicyEngine(load_policy(str(path)))


DOCS = [
    DocAttributes(Classification(c), department=d, region=r, tags=t)
    for c, d, r, t in product(
        LEVELS, (None, "a", "b", "c"), (None, "x", "y"), subsets(("g1", "g2", "t0"))
    )
]
PRINCIPALS = [
    Identity(
        tenant_id="t",
        user_id="u",
        clearance=Classification(c),
        departments=d,
        regions=r,
        tags=t,
    )
    for c, d, r, t in product(
        LEVELS, subsets(("a", "b")), subsets(("x", "y")), subsets(("g1", "g2", "t0"))
    )
]


def oracle(principal: Identity, doc: DocAttributes) -> bool:
    """Visible iff: classification at or below clearance; a document department/region is held by
    the principal (none means open); every gate tag the document carries is held."""
    if LEVELS.index(doc.classification.value) > LEVELS.index(principal.clearance.value):
        return False
    if doc.department is not None and doc.department not in principal.departments:
        return False
    if doc.region is not None and doc.region not in principal.regions:
        return False
    return all(tag in principal.tags for tag in doc.tags if tag in GATES)


def test_the_universe_has_the_expected_size() -> None:
    assert (len(DOCS), len(PRINCIPALS)) == (384, 512)


def test_allows_equals_the_oracle_for_every_principal_and_document(engine: PolicyEngine) -> None:
    mismatches = [
        (p, d)
        for p in PRINCIPALS
        for d in DOCS
        if engine.scope_for(p).allows(d) is not oracle(p, d)
    ]
    assert mismatches == []


def test_the_oracle_is_not_trivial() -> None:
    results = {oracle(p, d) for p in PRINCIPALS for d in DOCS}
    assert results == {True, False}
    visible = sum(oracle(p, d) for p in PRINCIPALS for d in DOCS)
    assert 0.05 < visible / (len(PRINCIPALS) * len(DOCS)) < 0.95


def test_the_sql_text_is_the_same_for_every_principal(engine: PolicyEngine) -> None:
    texts = {engine.scope_for(p).sql("d").text for p in PRINCIPALS}
    assert len(texts) == 1
    assert texts.pop() == (
        "d.classification = ANY(%(scope_clearance)s::text[])"
        " AND (d.department IS NULL OR d.department = ANY(%(scope_department)s::text[]))"
        " AND (d.region IS NULL OR d.region = ANY(%(scope_region)s::text[]))"
        " AND NOT (d.tags && %(scope_denied_tags)s::text[])"
    )


def test_the_sql_parameters_carry_the_principal_and_the_text_never_does(
    engine: PolicyEngine,
) -> None:
    principal = Identity(
        tenant_id="t",
        user_id="u",
        clearance=Classification.CONFIDENTIAL,
        departments=frozenset({"finance", "ops"}),
        regions=frozenset({"eu"}),
        tags=frozenset({"g1"}),
    )
    fragment = engine.scope_for(principal).sql("doc")
    assert fragment.params == {
        "scope_clearance": ["public", "internal", "confidential"],
        "scope_department": ["finance", "ops"],
        "scope_region": ["eu"],
        "scope_denied_tags": ["g2"],
    }
    for value in ("finance", "ops", "eu", "g1", "g2", "confidential"):
        assert value not in fragment.text
    assert "doc.classification" in fragment.text


def test_a_principal_with_nothing_still_gets_every_clause(engine: PolicyEngine) -> None:
    bare = Identity(tenant_id="t", user_id="u", clearance=Classification.PUBLIC)
    fragment = engine.scope_for(bare).sql("d")
    assert fragment.params == {
        "scope_clearance": ["public"],
        "scope_department": [],
        "scope_region": [],
        "scope_denied_tags": ["g1", "g2"],
    }
    assert fragment.text.count(" AND ") == 3


@pytest.mark.parametrize("alias", ["", "D", "d;drop", "d d", "1d", "d.x", "d" * 64, "d--"])
def test_an_unsafe_alias_is_refused(engine: PolicyEngine, alias: str) -> None:
    scope = engine.scope_for(PRINCIPALS[0])
    with pytest.raises(ValueError, match="alias"):
        scope.sql(alias)


def test_the_emitter_refuses_a_column_outside_its_whitelist() -> None:
    with pytest.raises(ValueError, match="not a scope column"):
        ScopeMatch("owner_user_id", ("x",))
    node = ScopeMatch.__new__(ScopeMatch)  # bypass the constructor check: the emitter has its own
    object.__setattr__(node, "column", "owner_user_id")
    object.__setattr__(node, "held", ("x",))
    with pytest.raises(ValueError, match="whitelisted"):
        node.sql("d")


def test_nodes_evaluate_as_documented() -> None:
    doc = DocAttributes(Classification.INTERNAL, department="a", tags=frozenset({"g1"}))
    assert ClassificationIn(("public", "internal")).matches(doc)
    assert not ClassificationIn(("public",)).matches(doc)
    assert ScopeMatch("department", ("a",)).matches(doc)
    assert not ScopeMatch("department", ()).matches(doc)
    assert ScopeMatch("region", ()).matches(doc)  # no region on the document: open
    assert not TagsDisjoint(("g1",)).matches(doc)
    assert TagsDisjoint(("g2",)).matches(doc)
    assert All(()).matches(doc)


@pytest.mark.parametrize(
    "attributes",
    [
        {"department": ""},
        {"department": "Finance"},
        {"region": "a b"},
        {"tags": frozenset({"ok", ""})},
        {"tags": frozenset({"bad tag"})},
        {"tags": frozenset(f"t{i}" for i in range(33))},
    ],
)
def test_malformed_document_attributes_are_refused(attributes: dict) -> None:
    with pytest.raises(ValueError):
        DocAttributes(Classification.PUBLIC, **attributes)


def test_attribute_free_documents_follow_the_legacy_clearance_rule(engine: PolicyEngine) -> None:
    """A document with no department, region or tags reduces to the original rule, taken from the
    frozen copy that outlives the old code."""
    for clearance, classification in product(LEVELS, LEVELS):
        identity = Identity(
            tenant_id="t", user_id="u", clearance=Classification(clearance), tags=frozenset({"x"})
        )
        legacy = legacy_allows(
            caller_tenant="t",
            caller_clearance=clearance,
            doc_tenant="t",
            doc_classification=classification,
        )
        doc = DocAttributes(Classification(classification))
        assert engine.scope_for(identity).allows(doc) is legacy
