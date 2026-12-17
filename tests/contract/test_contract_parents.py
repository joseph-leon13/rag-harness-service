"""Parent blocks and their lifecycle next to the postings, on both backends: what a reader may see,
and that deleting or replacing a document takes its parents, terms and identifiers together."""

import dataclasses

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import ParentBlock
from rag_harness_service.repositories.base import Bm25Params
from tests.authzhelpers import scope_allowing
from tests.lexicalhelpers import MODEL, QUERY, analyzer, indexed_chunk, terms_of_text

ALL = frozenset(Classification)
LOW = frozenset({Classification.PUBLIC, Classification.INTERNAL})


async def put(repo, tenant, doc, chunks, parents):
    return await repo.upsert_document(
        tenant, doc, chunks, owner_user_id="owner", source_name=f"{doc}.txt", parents=parents
    )


async def searches(repo, tenant="t1"):
    lexical = await repo.search_lexical(
        tenant,
        terms_of_text("alpha"),
        analyzer_version=analyzer().version,
        embedding_model=MODEL,
        query_embedding=QUERY,
        scope=scope_allowing(tenant, ALL),
        top_k=10,
        params=Bm25Params(k1=1.2, b=0.75),
    )
    by_identifier = await repo.search_identifiers(
        tenant,
        ["E1042"],
        analyzer_version=analyzer().version,
        embedding_model=MODEL,
        query_embedding=QUERY,
        scope=scope_allowing(tenant, ALL),
        top_k=10,
    )
    parents = await repo.get_parent_blocks(
        tenant, [("doc", "p1")], scope=scope_allowing(tenant, ALL)
    )
    return lexical, by_identifier, parents


def parented(doc="doc", text="alpha E1042"):
    return dataclasses.replace(indexed_chunk("t1", doc, 0, text), parent_id="p1")


async def test_unreadable_unknown_and_foreign_parent_keys_are_all_absent(repos):
    repo = repos.vectors
    await put(repo, "t1", "doc", [parented()], [ParentBlock("p1", "readable")])
    secret = dataclasses.replace(
        indexed_chunk("t1", "secret", 0, "alpha", classification=Classification.RESTRICTED),
        parent_id="p1",
    )
    await put(repo, "t1", "secret", [secret], [ParentBlock("p1", "hidden")])

    keys = [("doc", "p1"), ("secret", "p1"), ("doc", "nope"), ("ghost", "p1")]

    assert await repo.get_parent_blocks("t1", keys, scope=scope_allowing("t1", LOW)) == {
        ("doc", "p1"): "readable"
    }
    assert await repo.get_parent_blocks("t2", keys, scope=scope_allowing("t2", ALL)) == {}
    assert await repo.get_parent_blocks("t1", [], scope=scope_allowing("t1", ALL)) == {}


async def test_deleting_a_document_removes_parents_terms_and_identifiers(repos):
    repo = repos.vectors
    await put(repo, "t1", "doc", [parented()], [ParentBlock("p1", "parent text")])
    lexical, by_identifier, parents = await searches(repo)
    assert lexical and by_identifier and parents  # the three stores were really populated

    await repo.delete_document("t1", "doc")

    assert await searches(repo) == ([], [], {})


async def test_a_replacement_drops_the_old_parents_and_postings(repos):
    repo = repos.vectors
    await put(repo, "t1", "doc", [parented()], [ParentBlock("p1", "old parent")])
    replacement = dataclasses.replace(indexed_chunk("t1", "doc", 0, "beta"), parent_id="p2")

    await put(repo, "t1", "doc", [replacement], [ParentBlock("p2", "new parent")])

    lexical, by_identifier, parents = await searches(repo)
    assert (lexical, by_identifier, parents) == ([], [], {})
    assert await repo.get_parent_blocks("t1", [("doc", "p2")], scope=scope_allowing("t1", ALL)) == {
        ("doc", "p2"): "new parent"
    }


async def test_reclassifying_a_document_hides_its_parents_from_lower_readers(repos):
    repo = repos.vectors
    await put(repo, "t1", "doc", [parented()], [ParentBlock("p1", "parent text")])
    assert await repo.get_parent_blocks("t1", [("doc", "p1")], scope=scope_allowing("t1", LOW))

    await repo.reclassify_document("t1", "doc", Classification.RESTRICTED)

    assert (
        await repo.get_parent_blocks("t1", [("doc", "p1")], scope=scope_allowing("t1", LOW)) == {}
    )
    assert await repo.get_parent_blocks("t1", [("doc", "p1")], scope=scope_allowing("t1", ALL))
