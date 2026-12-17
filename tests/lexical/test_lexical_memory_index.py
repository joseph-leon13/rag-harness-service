"""The in-memory inverted index: maintained by the repository's upsert and delete hooks, scoped per
repository and tenant, and equal to the brute-force reference on a realistic corpus."""

import random

import pytest

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.repositories.base import Bm25Params
from rag_harness_service.repositories.memory import InMemoryVectorRepository
from tests.authzhelpers import scope_allowing
from tests.lexicalhelpers import (
    MODEL,
    QUERY,
    analyzer,
    assert_rankings_equivalent,
    brute_force,
    corpus_chunks,
    indexed_chunk,
    random_text,
    terms_of_text,
)

ALL = frozenset(Classification)
PARAMS = Bm25Params(k1=1.2, b=0.75)


async def put(repo, tenant, doc, chunks):
    await repo.upsert_document(tenant, doc, chunks, owner_user_id="o", source_name=f"{doc}.txt")


async def search(repo, text, tenant="t1", allowed=ALL):
    return await repo.search_lexical(
        tenant,
        terms_of_text(text),
        analyzer_version=analyzer().version,
        embedding_model=MODEL,
        query_embedding=QUERY,
        scope=scope_allowing(tenant, allowed),
        top_k=100,
        params=PARAMS,
    )


async def test_the_hooks_leave_no_postings_behind_after_replace_and_delete():
    repo = InMemoryVectorRepository()
    await put(repo, "t1", "doc", [indexed_chunk("t1", "doc", 0, "alpha beta E1042")])
    await put(repo, "t1", "doc", [indexed_chunk("t1", "doc", 0, "gamma")])

    assert repo._lexical._terms["t1"].keys() == {"gamma"}
    assert not repo._lexical._values["t1"]

    await repo.delete_document("t1", "doc")

    assert not repo._lexical._terms["t1"] and not repo._lexical._owned


async def test_two_repositories_share_nothing():
    first, second = InMemoryVectorRepository(), InMemoryVectorRepository()
    await put(first, "t1", "doc", [indexed_chunk("t1", "doc", 0, "alpha")])

    assert await search(second, "alpha") == []
    assert [h.chunk.doc_id for h in await search(first, "alpha")] == ["doc"]


async def test_one_document_removal_keeps_the_postings_of_the_others():
    repo = InMemoryVectorRepository()
    await put(repo, "t1", "a", [indexed_chunk("t1", "a", 0, "alpha")])
    await put(repo, "t1", "b", [indexed_chunk("t1", "b", 0, "alpha")])

    await repo.delete_document("t1", "a")

    assert [h.chunk.doc_id for h in await search(repo, "alpha")] == ["b"]


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
async def test_random_corpora_equal_the_reference_through_churn(seed):
    """Upserts, replacements and deletes in a random order, then every query agrees with the
    brute-force reference over the surviving chunks."""
    rng = random.Random(seed)
    repo = InMemoryVectorRepository()
    live: dict[str, list] = {}
    for _ in range(60):
        doc = f"doc{rng.randint(0, 11):02d}"
        if rng.random() < 0.25 and doc in live:
            await repo.delete_document("t1", doc)
            del live[doc]
            continue
        level = rng.choice(list(Classification))
        chunks = [
            indexed_chunk("t1", doc, i, random_text(rng), classification=level)
            for i in range(rng.randint(1, 3))
        ]
        await put(repo, "t1", doc, chunks)
        live[doc] = chunks
    survivors = [chunk for chunks in live.values() for chunk in chunks]

    for text in ("server timeout", "ERR-4031 cache", "latency queue worker backup"):
        for allowed in (ALL, frozenset({Classification.PUBLIC})):
            expected = brute_force(
                survivors, terms_of_text(text), allowed=allowed, k1=PARAMS.k1, b=PARAMS.b
            )
            assert_rankings_equivalent(await search(repo, text, allowed=allowed), expected)


async def test_the_memory_search_equals_the_reference_on_the_shared_corpus():
    repo = InMemoryVectorRepository()
    chunks = []
    for document in corpus_chunks("t1"):
        await put(repo, "t1", document[0].doc_id, document)
        chunks.extend(document)

    expected = brute_force(chunks, terms_of_text("server timeout"), allowed=ALL, k1=1.2, b=0.75)

    assert expected
    assert_rankings_equivalent(await search(repo, "server timeout"), expected)
