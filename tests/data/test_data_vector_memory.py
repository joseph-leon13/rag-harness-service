"""Spec items 1 and 2: score-descending search with filter-before-rank; tenant-scoped upsert."""

import pytest

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import ChunkRecord
from rag_harness_service.repositories.memory import InMemoryVectorRepository
from tests.authzhelpers import scope_allowing

ALL = frozenset(Classification)
MODEL = "m1"


def chunk(
    tenant: str,
    doc: str,
    index: int,
    embedding: tuple[float, ...],
    classification: Classification = Classification.PUBLIC,
) -> ChunkRecord:
    return ChunkRecord(
        tenant_id=tenant,
        doc_id=doc,
        chunk_id=f"{doc}#{index:05d}",
        text=f"{doc} {index}",
        embedding=embedding,
        classification=classification,
        embedding_model=MODEL,
    )


async def upsert(repo, tenant, doc, chunks, **kwargs):
    kwargs.setdefault("owner_user_id", "owner")
    kwargs.setdefault("source_name", f"{doc}.txt")
    return await repo.upsert_document(tenant, doc, chunks, **kwargs)


async def search(repo, tenant="t1", query=(1.0, 0.0), allowed=ALL, top_k=10, model=MODEL):
    return await repo.search(
        tenant, query, embedding_model=model, scope=scope_allowing(tenant, allowed), top_k=top_k
    )


async def test_three_hits_are_score_descending():
    repo = InMemoryVectorRepository()
    await upsert(
        repo,
        "t1",
        "a",
        [
            chunk("t1", "a", 0, (0.0, 1.0)),
            chunk("t1", "a", 1, (1.0, 1.0)),
            chunk("t1", "a", 2, (1.0, 0.0)),
        ],
    )
    await upsert(repo, "t1", "b", [chunk("t1", "b", 0, (1.0, 0.2))])

    hits = await search(repo)

    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert [h.chunk.chunk_id for h in hits] == ["a#00002", "b#00000", "a#00001", "a#00000"]


async def test_ties_break_by_chunk_id_ascending_without_type_error():
    repo = InMemoryVectorRepository()
    await upsert(repo, "t1", "z", [chunk("t1", "z", 0, (1.0, 0.0))])
    await upsert(
        repo, "t1", "a", [chunk("t1", "a", 1, (2.0, 0.0)), chunk("t1", "a", 0, (3.0, 0.0))]
    )

    hits = await search(repo)

    assert [h.chunk.chunk_id for h in hits] == ["a#00000", "a#00001", "z#00000"]


async def test_top_k_truncates_and_nonpositive_top_k_is_empty():
    repo = InMemoryVectorRepository()
    await upsert(repo, "t1", "a", [chunk("t1", "a", i, (1.0, float(i))) for i in range(4)])

    assert len(await search(repo, top_k=2)) == 2
    assert await search(repo, top_k=0) == []


async def test_other_tenant_never_displaces_allowed_chunk():
    repo = InMemoryVectorRepository()
    await upsert(repo, "t1", "mine", [chunk("t1", "mine", 0, (0.0, 1.0))])
    await upsert(repo, "t2", "theirs", [chunk("t2", "theirs", 0, (1.0, 0.0))])

    hits = await search(repo, tenant="t1", query=(1.0, 0.0), top_k=1)

    assert [h.chunk.doc_id for h in hits] == ["mine"]


async def test_unreadable_classification_never_displaces_allowed_chunk():
    repo = InMemoryVectorRepository()
    await upsert(
        repo, "t1", "secret", [chunk("t1", "secret", 0, (1.0, 0.0), Classification.RESTRICTED)]
    )
    await upsert(repo, "t1", "open", [chunk("t1", "open", 0, (0.0, 1.0))])

    hits = await search(
        repo, allowed=frozenset({Classification.PUBLIC, Classification.INTERNAL}), top_k=1
    )

    assert [h.chunk.doc_id for h in hits] == ["open"]


async def test_an_unreadable_document_and_an_unknown_tenant_return_nothing():
    repo = InMemoryVectorRepository()
    await upsert(repo, "t1", "a", [chunk("t1", "a", 0, (1.0, 0.0), Classification.RESTRICTED)])

    assert await search(repo, allowed=frozenset({Classification.PUBLIC})) == []
    assert await search(repo, tenant="nobody") == []


async def test_zero_norm_vectors_score_zero_without_error():
    repo = InMemoryVectorRepository()
    await upsert(repo, "t1", "a", [chunk("t1", "a", 0, (0.0, 0.0))])

    zero_chunk_hits = await search(repo)
    zero_query_hits = await search(repo, query=(0.0, 0.0))

    assert zero_chunk_hits[0].score == 0.0
    assert zero_query_hits[0].score == 0.0


async def test_dimension_mismatch_is_skipped_not_raised():
    repo = InMemoryVectorRepository()
    await upsert(repo, "t1", "a", [chunk("t1", "a", 0, (1.0, 0.0, 0.0))])

    assert await search(repo, query=(1.0, 0.0)) == []


async def test_same_doc_id_in_two_tenants_is_independent():
    repo = InMemoryVectorRepository()
    await upsert(repo, "t1", "doc", [chunk("t1", "doc", i, (1.0, 0.0)) for i in range(3)])
    await upsert(repo, "t2", "doc", [chunk("t2", "doc", 0, (1.0, 0.0))])

    # Re-upsert in t1 replaces only t1's chunks.
    await upsert(repo, "t1", "doc", [chunk("t1", "doc", 0, (1.0, 0.0))])
    assert await repo.count("t1") == 1
    assert await repo.count("t2") == 1

    # Delete in t2 leaves t1 intact.
    assert await repo.delete_document("t2", "doc") == 1
    assert await repo.count("t2") == 0
    assert await repo.count("t1") == 1


async def test_delete_missing_document_returns_zero_and_never_crosses_tenants():
    repo = InMemoryVectorRepository()
    await upsert(repo, "t1", "doc", [chunk("t1", "doc", 0, (1.0, 0.0))])

    assert await repo.delete_document("t2", "doc") == 0
    assert await repo.delete_document("t1", "missing") == 0
    assert await repo.count("t1") == 1


async def test_upsert_replaces_all_chunks_of_document():
    repo = InMemoryVectorRepository()
    await upsert(repo, "t1", "doc", [chunk("t1", "doc", i, (1.0, 0.0)) for i in range(3)])

    written = await upsert(repo, "t1", "doc", [chunk("t1", "doc", 0, (0.0, 1.0))])

    assert written == 1
    assert await repo.count("t1") == 1


@pytest.mark.parametrize(
    ("tenant", "doc"), [("other", "doc"), ("t1", "other-doc")], ids=["tenant", "doc_id"]
)
async def test_upsert_rejects_chunk_that_does_not_match_arguments(tenant, doc):
    repo = InMemoryVectorRepository()
    bad = chunk(tenant, doc, 0, (1.0, 0.0))

    with pytest.raises(ValueError):
        await upsert(repo, "t1", "doc", [bad])

    assert await repo.count("t1") == 0
    assert await repo.count(tenant) == 0


# --- atomic replace guard + classification read -------------------------------------------


async def test_get_document_classification_is_tenant_scoped_and_none_when_absent():
    repo = InMemoryVectorRepository()
    await upsert(repo, "t1", "d", [chunk("t1", "d", 0, (1.0, 0.0), Classification.RESTRICTED)])

    assert await repo.get_document_classification("t1", "d") is Classification.RESTRICTED
    assert await repo.get_document_classification("t2", "d") is None
    assert await repo.get_document_classification("t1", "nope") is None


async def test_guard_receives_existing_classification_or_none():
    repo = InMemoryVectorRepository()
    seen = []
    await upsert(repo, "t1", "d", [chunk("t1", "d", 0, (1.0, 0.0))], guard=seen.append)
    await upsert(
        repo,
        "t1",
        "d",
        [chunk("t1", "d", 0, (1.0, 0.0), Classification.INTERNAL)],
        guard=seen.append,
    )

    assert seen[0] is None
    assert seen[1].classification is Classification.PUBLIC


async def test_guard_raising_leaves_existing_chunks_intact_and_releases_the_lock():
    repo = InMemoryVectorRepository()
    await upsert(repo, "t1", "d", [chunk("t1", "d", 0, (1.0, 0.0), Classification.RESTRICTED)])

    def deny(existing):
        raise PermissionError("no")

    with pytest.raises(PermissionError):
        await upsert(
            repo,
            "t1",
            "d",
            [chunk("t1", "d", 0, (0.0, 1.0)), chunk("t1", "d", 1, (0.0, 1.0))],
            guard=deny,
        )

    assert await repo.count("t1") == 1
    assert await repo.get_document_classification("t1", "d") is Classification.RESTRICTED
    # lock released: a subsequent write must not hang
    import asyncio

    await asyncio.wait_for(upsert(repo, "t1", "d", [chunk("t1", "d", 0, (1.0, 0.0))]), timeout=2)
