"""The visibility predicate on both backends against an independent oracle.

The policy compiles to one tree with two evaluators (Python and SQL). The oracle in
tests/authz/test_authz_predicate.py is a third implementation written straight from the stated
semantics. Here the whole universe is loaded into a repository (384 documents: 4 classifications x
4 departments x 3 regions x 8 tag subsets, including documents with NO department or region) and
every one of the 512 principals queries it. Each read path the product has must return exactly the
set the oracle allows, on the in-memory reference AND on Postgres, so the two backends return the
same visible set on every leg (dense, lexical, identifier, parents, both stale counts, visible ids
and the single-document read).
"""

import dataclasses

import pytest

from rag_harness_service.authz.engine import PolicyEngine
from rag_harness_service.authz.loader import load_policy
from rag_harness_service.models.domain import ParentBlock
from rag_harness_service.repositories.base import Bm25Params
from tests.authz.test_authz_predicate import DOCS, POLICY, PRINCIPALS, oracle
from tests.lexicalhelpers import MODEL, QUERY, analyzer, indexed_chunk, terms_of_text

TENANT = "t1"
OTHER_MODEL = "m2"
OLD_ANALYZER = "a1-old"
PARAMS = Bm25Params(k1=1.2, b=0.75)
MISSING = "never-stored"


@pytest.fixture(scope="module")
def engine(tmp_path_factory: pytest.TempPathFactory) -> PolicyEngine:
    path = tmp_path_factory.mktemp("parity-policy") / "p.yaml"
    path.write_text(POLICY, encoding="utf-8")
    return PolicyEngine(load_policy(str(path)))


def doc_id(index: int) -> str:
    return f"d{index:03d}"


def other_model(index: int) -> bool:
    return index % 4 == 0  # stale embedding: searchable under no query of this suite


def old_analyzer(index: int) -> bool:
    return index % 3 == 0  # stale analyzer stamp: invisible to the lexical legs


def chunk_of(index: int):
    chunk = indexed_chunk(
        TENANT,
        doc_id(index),
        0,
        "alpha beta E1042",
        classification=DOCS[index].classification,
        model=OTHER_MODEL if other_model(index) else MODEL,
        analyzer_version=OLD_ANALYZER if old_analyzer(index) else None,
    )
    return dataclasses.replace(
        chunk,
        department=DOCS[index].department,
        region=DOCS[index].region,
        tags=DOCS[index].tags,
        parent_id="p0",
    )


async def load_universe(repo) -> None:
    for index in range(len(DOCS)):
        await repo.upsert_document(
            TENANT,
            doc_id(index),
            [chunk_of(index)],
            owner_user_id="owner",
            source_name=f"{doc_id(index)}.txt",
            parents=[ParentBlock("p0", f"parent of {doc_id(index)}")],
        )


def expected_for(principal) -> dict[str, frozenset[str]]:
    """What each leg must return for `principal`, from the oracle alone."""
    allowed = {index for index, doc in enumerate(DOCS) if oracle(principal, doc)}
    current = {i for i in allowed if not other_model(i)}
    searchable = {i for i in current if not old_analyzer(i)}
    return {
        "dense": frozenset(doc_id(i) for i in current),
        "lexical": frozenset(doc_id(i) for i in searchable),
        "identifiers": frozenset(doc_id(i) for i in searchable),
        "parents": frozenset(doc_id(i) for i in allowed),
        "visible_ids": frozenset(doc_id(i) for i in allowed),
        "stale_embeddings": frozenset({len(allowed - current)}),
        "stale_analyzer": frozenset({len(current - searchable)}),
    }


async def observed_for(repo, scope) -> dict[str, frozenset]:
    every_doc = [doc_id(i) for i in range(len(DOCS))]
    version = analyzer().version
    dense = await repo.search(
        TENANT, QUERY, embedding_model=MODEL, scope=scope, top_k=len(DOCS) + 10
    )
    lexical = await repo.search_lexical(
        TENANT,
        terms_of_text("alpha"),
        analyzer_version=version,
        embedding_model=MODEL,
        query_embedding=QUERY,
        scope=scope,
        top_k=len(DOCS) + 10,
        params=PARAMS,
    )
    identifiers = await repo.search_identifiers(
        TENANT,
        ["E1042"],
        analyzer_version=version,
        embedding_model=MODEL,
        query_embedding=QUERY,
        scope=scope,
        top_k=len(DOCS) + 10,
    )
    parents = await repo.get_parent_blocks(TENANT, [(d, "p0") for d in every_doc], scope=scope)
    visible_ids = await repo.visible_doc_ids(TENANT, [*every_doc, MISSING], scope=scope)
    stale_embeddings = await repo.count_stale_embeddings(
        TENANT, embedding_model=MODEL, embedding_dim=len(QUERY), scope=scope
    )
    stale_analyzer = await repo.count_stale_analyzer(
        TENANT,
        analyzer_version=version,
        embedding_model=MODEL,
        embedding_dim=len(QUERY),
        scope=scope,
    )
    return {
        "dense": frozenset(hit.chunk.doc_id for hit in dense),
        "lexical": frozenset(hit.chunk.doc_id for hit in lexical),
        "identifiers": frozenset(hit.chunk.doc_id for hit in identifiers),
        "parents": frozenset(d for d, _ in parents),
        "visible_ids": visible_ids,
        "stale_embeddings": frozenset({stale_embeddings}),
        "stale_analyzer": frozenset({stale_analyzer}),
    }


async def test_every_read_path_returns_exactly_the_oracles_set_for_every_principal(repos, engine):
    await load_universe(repos.vectors)

    mismatches: list[tuple[int, str]] = []
    for number, principal in enumerate(PRINCIPALS):
        scope = engine.scope_for(dataclasses.replace(principal, tenant_id=TENANT))
        expected = expected_for(principal)
        observed = await observed_for(repos.vectors, scope)
        mismatches.extend((number, leg) for leg in expected if observed[leg] != expected[leg])

    assert mismatches == []


async def test_the_single_document_read_agrees_with_the_oracle(repos, engine):
    await load_universe(repos.vectors)

    mismatches = []
    for number, principal in enumerate(PRINCIPALS):
        scope = engine.scope_for(dataclasses.replace(principal, tenant_id=TENANT))
        # a different slice of the documents per principal keeps the statement count small while
        # every document is read by some principals, from every kind of principal
        for index in range(number % 8, len(DOCS), 8):
            found = await repos.vectors.get_visible_document(TENANT, doc_id(index), scope=scope)
            if (found is not None) is not oracle(principal, DOCS[index]):
                mismatches.append((number, index))
        assert await repos.vectors.get_visible_document(TENANT, MISSING, scope=scope) is None

    assert mismatches == []


async def test_documents_without_a_department_or_region_are_open_documents(repos, engine):
    await load_universe(repos.vectors)
    unscoped = [i for i, doc in enumerate(DOCS) if doc.department is None and doc.region is None]
    bare = next(
        p
        for p in PRINCIPALS
        if not p.departments and not p.regions and not p.tags and p.clearance.value == "restricted"
    )
    scope = engine.scope_for(dataclasses.replace(bare, tenant_id=TENANT))

    visible = await repos.vectors.visible_doc_ids(
        TENANT, [doc_id(i) for i in unscoped], scope=scope
    )

    # a principal who holds no attribute still reads every unscoped document that carries no gate
    # tag; the department- and region-scoped ones stay hidden from them
    assert visible == {doc_id(i) for i in unscoped if not (DOCS[i].tags & {"g1", "g2"})}
    assert visible
    scoped = [i for i, doc in enumerate(DOCS) if doc.department is not None]
    assert not await repos.vectors.visible_doc_ids(TENANT, [doc_id(i) for i in scoped], scope=scope)


def test_the_universe_exercises_every_leg_and_every_dimension():
    """The comparison above is not vacuous: each leg sees both visible and hidden documents."""
    sample = next(
        p
        for p in PRINCIPALS
        if p.clearance.value == "confidential"
        and p.departments == {"a"}
        and p.regions == {"x"}
        and p.tags == {"g1"}
    )
    expected = expected_for(sample)
    total = len(DOCS)
    for leg in ("dense", "lexical", "identifiers", "parents", "visible_ids"):
        assert 0 < len(expected[leg]) < total
    assert expected["stale_embeddings"] != {0}
    assert expected["stale_analyzer"] != {0}
