"""In-memory VectorRepository reference semantics for the phase 2 contract: documents table,
ownership, per-chunk embedding model/dimension, delete, reclassify, stale-embedding counting."""

import asyncio
import dataclasses
from datetime import UTC, datetime

import pytest

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import ChunkRecord, DocumentInfo
from rag_harness_service.repositories.memory import InMemoryVectorRepository
from tests.authzhelpers import scope_allowing

ALL = frozenset(Classification)
PUBLIC_ONLY = frozenset({Classification.PUBLIC})


def chunk(
    tenant: str = "t1",
    doc: str = "d",
    index: int = 0,
    embedding: tuple[float, ...] = (1.0, 0.0),
    classification: Classification = Classification.PUBLIC,
    model: str = "m1",
    chunk_id: str | None = None,
) -> ChunkRecord:
    return ChunkRecord(
        tenant_id=tenant,
        doc_id=doc,
        chunk_id=chunk_id or f"{doc}#{index:05d}",
        text=f"{doc} {index}",
        embedding=embedding,
        classification=classification,
        embedding_model=model,
    )


async def put(repo, chunks, tenant="t1", doc="d", owner="alice", source="a.txt", **kwargs):
    return await repo.upsert_document(
        tenant, doc, chunks, owner_user_id=owner, source_name=source, **kwargs
    )


async def search(repo, tenant="t1", query=(1.0, 0.0), model="m1", allowed=ALL, top_k=10):
    return await repo.search(
        tenant, query, embedding_model=model, scope=scope_allowing(tenant, allowed), top_k=top_k
    )


def test_chunk_record_requires_an_embedding_model():
    with pytest.raises(TypeError):
        ChunkRecord("t", "d", "d#0", "x", (1.0,), Classification.PUBLIC)  # type: ignore[call-arg]


# --- document row ---------------------------------------------------------------------------


async def test_upsert_creates_a_document_row_with_owner_and_facts():
    repo = InMemoryVectorRepository()
    before = datetime.now(UTC)
    await put(repo, [chunk(index=0), chunk(index=1)], source="notes.txt")

    info = await repo.get_document_unscoped("t1", "d")

    assert isinstance(info, DocumentInfo)
    assert (info.tenant_id, info.doc_id, info.owner_user_id) == ("t1", "d", "alice")
    assert (info.classification, info.source_name) == (Classification.PUBLIC, "notes.txt")
    assert (info.embedding_model, info.embedding_dim, info.chunk_count) == ("m1", 2, 2)
    assert before <= info.created_at <= info.updated_at


async def test_replacement_keeps_owner_and_created_at_but_not_the_rest():
    repo = InMemoryVectorRepository()
    await put(repo, [chunk(index=0), chunk(index=1)], owner="alice", source="a.txt")
    first = await repo.get_document_unscoped("t1", "d")

    await put(
        repo,
        [chunk(embedding=(1.0, 0.0, 0.0), model="m2", classification=Classification.INTERNAL)],
        owner="mallory",
        source="b.txt",
    )
    second = await repo.get_document_unscoped("t1", "d")

    assert second.owner_user_id == "alice"
    assert second.created_at == first.created_at
    assert second.updated_at >= first.updated_at
    assert (second.source_name, second.embedding_model, second.embedding_dim) == ("b.txt", "m2", 3)
    assert (second.classification, second.chunk_count) == (Classification.INTERNAL, 1)
    assert await repo.count("t1") == 1


async def test_get_document_is_tenant_scoped_and_none_when_absent():
    repo = InMemoryVectorRepository()
    await put(repo, [chunk()])

    assert await repo.get_document_unscoped("t2", "d") is None
    assert await repo.get_document_unscoped("t1", "nope") is None
    assert await repo.get_document_classification("t2", "d") is None
    assert await repo.get_document_classification("t1", "d") is Classification.PUBLIC


async def test_guard_sees_none_for_a_new_document_then_the_existing_info():
    repo = InMemoryVectorRepository()
    seen: list[DocumentInfo | None] = []
    await put(repo, [chunk()], guard=seen.append)
    await put(repo, [chunk()], owner="bob", guard=seen.append)

    assert seen[0] is None
    assert seen[1].owner_user_id == "alice"


async def test_guard_raising_changes_nothing_and_releases_the_lock():
    repo = InMemoryVectorRepository()
    await put(repo, [chunk(classification=Classification.RESTRICTED)])
    before = await repo.get_document_unscoped("t1", "d")

    def deny(existing):
        raise PermissionError("no")

    with pytest.raises(PermissionError):
        await put(repo, [chunk(index=0), chunk(index=1)], guard=deny)

    assert await repo.get_document_unscoped("t1", "d") == before
    assert await repo.count("t1") == 1
    await asyncio.wait_for(put(repo, [chunk()]), timeout=2)


# --- upsert validation: ValueError and nothing written ---------------------------------------


@pytest.mark.parametrize(
    "bad_chunks",
    [
        [],
        [chunk(), chunk(chunk_id="d#00000")],
        [chunk(index=0), chunk(index=1, classification=Classification.INTERNAL)],
        [chunk(index=0), chunk(index=1, model="other")],
        [chunk(index=0), chunk(index=1, embedding=(1.0, 0.0, 0.0))],
        [chunk(model="")],
        [chunk(embedding=())],
        [chunk(embedding=(1.0,) * 16_001)],
        [chunk(tenant="other")],
        [chunk(doc="other")],
    ],
    ids=[
        "empty",
        "duplicate-chunk-id",
        "mixed-classification",
        "mixed-model",
        "mixed-dimension",
        "empty-model",
        "zero-dimension",
        "dimension-over-16000",
        "foreign-tenant",
        "foreign-doc",
    ],
)
async def test_invalid_upsert_raises_and_writes_nothing(bad_chunks):
    repo = InMemoryVectorRepository()
    await put(repo, [chunk(embedding=(0.0, 1.0))])
    before = await repo.get_document_unscoped("t1", "d")

    with pytest.raises(ValueError):
        await put(repo, bad_chunks)

    assert await repo.get_document_unscoped("t1", "d") == before
    assert await repo.count("t1") == 1
    assert await repo.count("other") == 0


async def test_dimension_16000_is_accepted():
    repo = InMemoryVectorRepository()
    assert await put(repo, [chunk(embedding=(1.0,) * 16_000)]) == 1


async def test_invalid_upsert_never_calls_the_guard():
    repo = InMemoryVectorRepository()
    calls = []

    with pytest.raises(ValueError):
        await put(repo, [], guard=calls.append)

    assert calls == []


# --- search: model and dimension are part of the filter ---------------------------------------


async def test_search_compares_only_the_same_model():
    repo = InMemoryVectorRepository()
    await put(repo, [chunk(doc="a", model="m1")], doc="a")
    await put(repo, [chunk(doc="b", model="m2")], doc="b")

    assert [h.chunk.doc_id for h in await search(repo, model="m1")] == ["a"]
    assert [h.chunk.doc_id for h in await search(repo, model="m2")] == ["b"]
    assert await search(repo, model="m3") == []


async def test_two_models_with_the_same_dimension_are_never_cross_scored():
    # The Phase 1 bug: same-dimension vectors of different models were scored against each other.
    repo = InMemoryVectorRepository()
    await put(repo, [chunk(model="old", embedding=(1.0, 0.0))])

    assert await search(repo, model="new", query=(1.0, 0.0)) == []


async def test_search_skips_other_dimensions_of_the_same_model():
    repo = InMemoryVectorRepository()
    await put(repo, [chunk(embedding=(1.0, 0.0, 0.0))])

    assert await search(repo, query=(1.0, 0.0)) == []


async def test_ties_break_by_codepoint_order_not_locale():
    repo = InMemoryVectorRepository()
    ids = ["b#2", "B#1", "a#3", "a_1", "a-1", "A#0"]
    await put(repo, [chunk(chunk_id=cid) for cid in ids])

    hits = await search(repo)

    assert [h.chunk.chunk_id for h in hits] == sorted(ids)
    assert [h.chunk.chunk_id for h in hits][:2] == ["A#0", "B#1"]


async def test_zero_query_and_zero_chunk_score_exactly_zero_never_nan():
    repo = InMemoryVectorRepository()
    await put(repo, [chunk(embedding=(0.0, 0.0))])

    assert (await search(repo, query=(1.0, 0.0)))[0].score == 0.0
    assert (await search(repo, query=(0.0, 0.0)))[0].score == 0.0


@pytest.mark.parametrize("top_k", [0, -1])
async def test_non_positive_top_k_returns_nothing(top_k):
    repo = InMemoryVectorRepository()
    await put(repo, [chunk()])

    assert await search(repo, top_k=top_k) == []


# --- delete ---------------------------------------------------------------------------------


async def test_delete_removes_document_and_chunks_and_reports_count():
    repo = InMemoryVectorRepository()
    await put(repo, [chunk(index=i) for i in range(3)])

    assert await repo.delete_document("t1", "d") == 3
    assert await repo.get_document_unscoped("t1", "d") is None
    assert await repo.count("t1") == 0
    assert await search(repo) == []


async def test_delete_absent_is_zero_and_the_guard_is_not_called():
    repo = InMemoryVectorRepository()
    calls = []

    assert await repo.delete_document("t1", "nope", guard=calls.append) == 0
    assert calls == []


async def test_delete_guard_receives_info_and_a_raise_deletes_nothing():
    repo = InMemoryVectorRepository()
    await put(repo, [chunk(index=0), chunk(index=1)])
    seen = []

    def deny(info):
        seen.append(info)
        raise PermissionError("not the owner")

    with pytest.raises(PermissionError):
        await repo.delete_document("t1", "d", guard=deny)

    assert seen[0].owner_user_id == "alice"
    assert await repo.count("t1") == 2
    assert await repo.delete_document("t1", "d", guard=seen.append) == 2


async def test_delete_never_crosses_tenants():
    repo = InMemoryVectorRepository()
    await put(repo, [chunk()])

    assert await repo.delete_document("t2", "d") == 0
    assert await repo.count("t1") == 1


# --- reclassify -----------------------------------------------------------------------------


async def test_reclassify_changes_what_search_sees_and_returns_the_updated_info():
    repo = InMemoryVectorRepository()
    await put(repo, [chunk(index=0), chunk(index=1)])
    before = await repo.get_document_unscoped("t1", "d")

    updated = await repo.reclassify_document("t1", "d", Classification.RESTRICTED)

    assert updated.classification is Classification.RESTRICTED
    assert updated.updated_at >= before.updated_at
    assert (
        dataclasses.replace(
            updated, classification=before.classification, updated_at=before.updated_at
        )
        == before
    )
    assert await search(repo, allowed=PUBLIC_ONLY) == []
    hits = await search(repo, allowed=ALL)
    assert {h.chunk.classification for h in hits} == {Classification.RESTRICTED}
    assert await repo.get_document_classification("t1", "d") is Classification.RESTRICTED


async def test_reclassify_down_makes_the_document_visible_again():
    repo = InMemoryVectorRepository()
    await put(repo, [chunk(classification=Classification.RESTRICTED)])
    assert await search(repo, allowed=PUBLIC_ONLY) == []

    await repo.reclassify_document("t1", "d", Classification.PUBLIC)

    assert len(await search(repo, allowed=PUBLIC_ONLY)) == 1


async def test_reclassify_absent_is_none_and_the_guard_is_not_called():
    repo = InMemoryVectorRepository()
    calls = []

    assert (
        await repo.reclassify_document("t1", "d", Classification.PUBLIC, guard=calls.append) is None
    )
    await put(repo, [chunk()])
    assert (
        await repo.reclassify_document("t2", "d", Classification.PUBLIC, guard=calls.append) is None
    )
    assert calls == []


async def test_reclassify_guard_raising_changes_nothing():
    repo = InMemoryVectorRepository()
    await put(repo, [chunk()])
    before = await repo.get_document_unscoped("t1", "d")

    def deny(info):
        raise PermissionError("no")

    with pytest.raises(PermissionError):
        await repo.reclassify_document("t1", "d", Classification.RESTRICTED, guard=deny)

    assert await repo.get_document_unscoped("t1", "d") == before
    assert len(await search(repo, allowed=PUBLIC_ONLY)) == 1


# --- stale embeddings -----------------------------------------------------------------------


async def test_count_stale_counts_other_model_or_dimension_in_readable_documents():
    repo = InMemoryVectorRepository()
    await put(repo, [chunk(doc="current", index=i) for i in range(2)], doc="current")
    await put(repo, [chunk(doc="oldmodel", model="old", index=i) for i in range(3)], doc="oldmodel")
    await put(repo, [chunk(doc="otherdim", embedding=(1.0, 0.0, 0.0))], doc="otherdim")

    stale = await repo.count_stale_embeddings(
        "t1", embedding_model="m1", embedding_dim=2, scope=scope_allowing("t1", ALL)
    )

    assert stale == 4


async def test_count_stale_ignores_unreadable_documents_and_other_tenants():
    repo = InMemoryVectorRepository()
    hidden = chunk(doc="hidden", model="old", classification=Classification.RESTRICTED)
    await put(repo, [hidden], doc="hidden")
    await put(repo, [chunk(tenant="t2", doc="x", model="old")], tenant="t2", doc="x")

    readable = await repo.count_stale_embeddings(
        "t1", embedding_model="m1", embedding_dim=2, scope=scope_allowing("t1", PUBLIC_ONLY)
    )
    everything = await repo.count_stale_embeddings(
        "t1", embedding_model="m1", embedding_dim=2, scope=scope_allowing("t1", ALL)
    )

    assert (readable, everything) == (0, 1)


@pytest.mark.parametrize("tenant", ["t1", "nobody"])
async def test_count_stale_is_zero_when_everything_matches_or_the_tenant_is_empty(tenant):
    repo = InMemoryVectorRepository()
    await put(repo, [chunk()])

    stale = await repo.count_stale_embeddings(
        tenant, embedding_model="m1", embedding_dim=2, scope=scope_allowing(tenant, ALL)
    )

    assert stale == 0


# --- concurrency ----------------------------------------------------------------------------


async def test_concurrent_first_uploads_of_one_doc_id_keep_the_first_owner():
    repo = InMemoryVectorRepository()
    seen_by_guard: list[str | None] = []

    def record(existing):
        seen_by_guard.append(None if existing is None else existing.owner_user_id)

    await asyncio.gather(*(put(repo, [chunk()], owner=f"user-{i}", guard=record) for i in range(8)))

    info = await repo.get_document_unscoped("t1", "d")
    assert info.owner_user_id == "user-0"
    assert seen_by_guard == [None] + ["user-0"] * 7
    assert await repo.count("t1") == 1
