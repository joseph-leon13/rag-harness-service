"""Vector repository contract: identical behavior on the in-memory reference and on Postgres."""

import asyncio
from collections.abc import Sequence

import numpy as np
import pytest

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import ChunkRecord, DocumentInfo
from tests.authzhelpers import default_engine, scope_allowing

ALL = frozenset(Classification)
LOW = frozenset({Classification.PUBLIC, Classification.INTERNAL})
MODEL = "m1"


def chunk(
    tenant: str,
    doc: str,
    index: int,
    embedding: Sequence[float],
    classification: Classification = Classification.PUBLIC,
    *,
    model: str = MODEL,
    chunk_id: str | None = None,
    metadata: dict[str, str] | None = None,
) -> ChunkRecord:
    return ChunkRecord(
        tenant_id=tenant,
        doc_id=doc,
        chunk_id=chunk_id or f"{doc}#{index:05d}",
        text=f"{doc} {index}",
        embedding=tuple(embedding),
        classification=classification,
        metadata=metadata or {},
        embedding_model=model,
    )


async def upsert(repo, tenant, doc, chunks, **kwargs):
    kwargs.setdefault("owner_user_id", "owner")
    kwargs.setdefault("source_name", f"{doc}.txt")
    return await repo.upsert_document(tenant, doc, chunks, **kwargs)


async def search(repo, tenant="t1", query=(1.0, 0.0), allowed=ALL, top_k=10, model=MODEL):
    return await repo.search(
        tenant, query, embedding_model=model, scope=scope_allowing(tenant, allowed), top_k=top_k
    )


# --- ported from test_data_vector_memory.py --------------------------------------------------


async def test_hits_are_score_descending(repos):
    repo = repos.vectors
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
    await upsert(repo, "t1", "b", [chunk("t1", "b", 0, (1.0, 0.25))])

    hits = await search(repo)

    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert [h.chunk.chunk_id for h in hits] == ["a#00002", "b#00000", "a#00001", "a#00000"]


async def test_ties_break_by_chunk_id_ascending(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "z", [chunk("t1", "z", 0, (1.0, 0.0))])
    await upsert(
        repo, "t1", "a", [chunk("t1", "a", 1, (2.0, 0.0)), chunk("t1", "a", 0, (4.0, 0.0))]
    )

    hits = await search(repo)

    assert [h.chunk.chunk_id for h in hits] == ["a#00000", "a#00001", "z#00000"]


async def test_top_k_truncates_and_nonpositive_top_k_is_empty(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "a", [chunk("t1", "a", i, (1.0, float(i))) for i in range(4)])

    assert len(await search(repo, top_k=2)) == 2
    assert await search(repo, top_k=0) == []
    assert await search(repo, top_k=-3) == []


async def test_other_tenant_never_displaces_allowed_chunk(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "mine", [chunk("t1", "mine", 0, (0.0, 1.0))])
    await upsert(repo, "t2", "theirs", [chunk("t2", "theirs", 0, (1.0, 0.0))])

    hits = await search(repo, tenant="t1", top_k=1)

    assert [h.chunk.doc_id for h in hits] == ["mine"]


async def test_unreadable_classification_never_displaces_allowed_chunk(repos):
    repo = repos.vectors
    await upsert(
        repo, "t1", "secret", [chunk("t1", "secret", 0, (1.0, 0.0), Classification.RESTRICTED)]
    )
    await upsert(repo, "t1", "open", [chunk("t1", "open", 0, (0.0, 1.0))])

    hits = await search(repo, allowed=LOW, top_k=1)

    assert [h.chunk.doc_id for h in hits] == ["open"]


async def test_an_unreadable_document_and_an_unknown_tenant_return_nothing(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "a", [chunk("t1", "a", 0, (1.0, 0.0), Classification.RESTRICTED)])

    assert await search(repo, allowed=frozenset({Classification.PUBLIC})) == []
    assert await search(repo, tenant="nobody") == []


async def test_zero_norm_chunk_and_query_score_zero(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "a", [chunk("t1", "a", 0, (0.0, 0.0))])
    await upsert(repo, "t1", "b", [chunk("t1", "b", 0, (1.0, 0.0))])

    by_zero_chunk = {h.chunk.doc_id: h.score for h in await search(repo)}
    by_zero_query = {h.chunk.doc_id: h.score for h in await search(repo, query=(0.0, 0.0))}

    assert by_zero_chunk["a"] == 0.0
    assert by_zero_chunk["b"] == pytest.approx(1.0, abs=1e-6)
    assert by_zero_query == {"a": 0.0, "b": 0.0}


async def test_zero_norm_chunk_never_outranks_a_real_match(repos):
    """pgvector's 0/0 is NaN and NaN sorts above every number: the guard must keep it below."""
    repo = repos.vectors
    await upsert(repo, "t1", "a", [chunk("t1", "a", 0, (0.0, 0.0))])
    await upsert(repo, "t1", "b", [chunk("t1", "b", 0, (0.0, 1.0))])

    hits = await search(repo, query=(0.5, 1.0), top_k=1)

    assert [h.chunk.doc_id for h in hits] == ["b"]


async def test_dimension_mismatch_is_skipped_not_raised(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "a", [chunk("t1", "a", 0, (1.0, 0.0, 0.0))])

    assert await search(repo, query=(1.0, 0.0)) == []
    assert await search(repo, query=()) == []


async def test_same_doc_id_in_two_tenants_is_independent(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "doc", [chunk("t1", "doc", i, (1.0, 0.0)) for i in range(3)])
    await upsert(repo, "t2", "doc", [chunk("t2", "doc", 0, (1.0, 0.0))])

    await upsert(repo, "t1", "doc", [chunk("t1", "doc", 0, (1.0, 0.0))])
    assert await repo.count("t1") == 1
    assert await repo.count("t2") == 1

    assert await repo.delete_document("t2", "doc") == 1
    assert await repo.count("t2") == 0
    assert await repo.count("t1") == 1


async def test_delete_missing_document_returns_zero_and_never_crosses_tenants(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "doc", [chunk("t1", "doc", 0, (1.0, 0.0))])

    assert await repo.delete_document("t2", "doc") == 0
    assert await repo.delete_document("t1", "missing") == 0
    assert await repo.count("t1") == 1


async def test_upsert_replaces_all_chunks_of_document(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "doc", [chunk("t1", "doc", i, (1.0, 0.0)) for i in range(3)])

    written = await upsert(repo, "t1", "doc", [chunk("t1", "doc", 0, (0.0, 1.0))])

    assert written == 1
    assert await repo.count("t1") == 1
    assert (await repo.get_document_unscoped("t1", "doc")).chunk_count == 1


@pytest.mark.parametrize(
    ("tenant", "doc"), [("other", "doc"), ("t1", "other-doc")], ids=["tenant", "doc_id"]
)
async def test_upsert_rejects_chunk_that_does_not_match_arguments(repos, tenant, doc):
    repo = repos.vectors

    with pytest.raises(ValueError):
        await upsert(repo, "t1", "doc", [chunk(tenant, doc, 0, (1.0, 0.0))])

    assert await repo.count("t1") == 0
    assert await repo.count(tenant) == 0


# --- upsert validation: every refusal leaves the existing document untouched ---------------


def _bad_batches() -> dict[str, list[ChunkRecord]]:
    return {
        "empty": [],
        "duplicate_chunk_id": [chunk("t1", "d", 0, (1.0, 0.0)), chunk("t1", "d", 0, (0.0, 1.0))],
        "mixed_dimension": [chunk("t1", "d", 0, (1.0, 0.0)), chunk("t1", "d", 1, (1.0, 0.0, 0.0))],
        "mixed_model": [
            chunk("t1", "d", 0, (1.0, 0.0)),
            chunk("t1", "d", 1, (1.0, 0.0), model="x"),
        ],
        "mixed_classification": [
            chunk("t1", "d", 0, (1.0, 0.0)),
            chunk("t1", "d", 1, (1.0, 0.0), Classification.INTERNAL),
        ],
        "empty_model": [chunk("t1", "d", 0, (1.0, 0.0), model="")],
        "zero_dimension": [chunk("t1", "d", 0, ())],
        "dimension_over_limit": [chunk("t1", "d", 0, (1.0,) * 16_001)],
    }


@pytest.mark.parametrize("case", sorted(_bad_batches()))
async def test_invalid_upsert_raises_value_error_and_writes_nothing(repos, case):
    repo = repos.vectors
    await upsert(repo, "t1", "d", [chunk("t1", "d", 7, (1.0, 0.0), Classification.INTERNAL)])
    before = await repo.get_document_unscoped("t1", "d")

    with pytest.raises(ValueError):
        await upsert(repo, "t1", "d", _bad_batches()[case])

    assert await repo.get_document_unscoped("t1", "d") == before
    assert await repo.count("t1") == 1
    assert [h.chunk.chunk_id for h in await search(repo)] == ["d#00007"]


async def test_invalid_upsert_of_new_document_creates_no_document_row(repos):
    repo = repos.vectors
    with pytest.raises(ValueError):
        await upsert(repo, "t1", "d", _bad_batches()["mixed_model"])
    assert await repo.get_document_unscoped("t1", "d") is None


# --- document row: ownership, created_at, tenant scoping ------------------------------------


async def test_new_document_row_records_owner_source_model_and_dimension(repos):
    repo = repos.vectors
    await upsert(
        repo,
        "t1",
        "d",
        [chunk("t1", "d", 0, (1.0, 0.0, 0.0), Classification.CONFIDENTIAL)],
        owner_user_id="alice",
        source_name="report.pdf",
    )

    info = await repo.get_document_unscoped("t1", "d")

    assert isinstance(info, DocumentInfo)
    assert (info.tenant_id, info.doc_id, info.owner_user_id) == ("t1", "d", "alice")
    assert info.classification is Classification.CONFIDENTIAL
    assert (info.source_name, info.embedding_model, info.embedding_dim) == (
        "report.pdf",
        MODEL,
        3,
    )
    assert info.chunk_count == 1
    assert info.created_at <= info.updated_at


async def test_replacement_keeps_owner_and_created_at_but_updates_the_rest(repos):
    repo = repos.vectors
    await upsert(
        repo, "t1", "d", [chunk("t1", "d", 0, (1.0, 0.0))], owner_user_id="alice", source_name="a"
    )
    first = await repo.get_document_unscoped("t1", "d")

    await upsert(
        repo,
        "t1",
        "d",
        [
            chunk("t1", "d", 0, (0.0, 1.0, 0.0), Classification.INTERNAL, model="m2"),
            chunk("t1", "d", 1, (0.0, 0.0, 1.0), Classification.INTERNAL, model="m2"),
        ],
        owner_user_id="mallory",
        source_name="b",
    )
    second = await repo.get_document_unscoped("t1", "d")

    assert second.owner_user_id == "alice"
    assert second.created_at == first.created_at
    assert second.updated_at >= first.updated_at
    assert (second.source_name, second.chunk_count) == ("b", 2)
    assert (second.embedding_model, second.embedding_dim) == ("m2", 3)
    assert second.classification is Classification.INTERNAL
    hits = await search(repo, query=(0.0, 1.0, 0.0), model="m2")
    assert [h.chunk.chunk_id for h in hits] == ["d#00000", "d#00001"]
    assert await search(repo) == []  # the old model/dimension is gone


async def test_get_document_is_tenant_scoped_and_none_when_absent(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "d", [chunk("t1", "d", 0, (1.0, 0.0), Classification.RESTRICTED)])

    assert (await repo.get_document_unscoped("t1", "d")).doc_id == "d"
    assert await repo.get_document_unscoped("t2", "d") is None
    assert await repo.get_document_unscoped("t1", "nope") is None
    assert await repo.get_document_classification("t1", "d") is Classification.RESTRICTED
    assert await repo.get_document_classification("t2", "d") is None
    assert await repo.get_document_classification("t1", "nope") is None


async def test_hit_chunks_carry_metadata_and_the_documents_current_classification(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "d", [chunk("t1", "d", 0, (1.0, 0.0), metadata={"page": "3"})])
    await repo.reclassify_document("t1", "d", Classification.CONFIDENTIAL)

    (hit,) = await search(repo)

    assert hit.chunk.classification is Classification.CONFIDENTIAL
    assert dict(hit.chunk.metadata) == {"page": "3"}
    assert (hit.chunk.tenant_id, hit.chunk.doc_id, hit.chunk.embedding_model) == ("t1", "d", MODEL)
    assert hit.chunk.text == "d 0"


# --- guards ---------------------------------------------------------------------------------


async def test_upsert_guard_receives_existing_info_or_none(repos):
    repo = repos.vectors
    seen: list[DocumentInfo | None] = []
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
    assert seen[1].owner_user_id == "owner"


async def test_raising_upsert_guard_changes_nothing_and_releases_the_lock(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "d", [chunk("t1", "d", 0, (1.0, 0.0), Classification.RESTRICTED)])
    before = await repo.get_document_unscoped("t1", "d")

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
    assert await repo.get_document_unscoped("t1", "d") == before
    await asyncio.wait_for(upsert(repo, "t1", "d", [chunk("t1", "d", 0, (1.0, 0.0))]), timeout=3)


async def test_raising_guard_on_a_new_document_creates_nothing(repos):
    repo = repos.vectors

    def deny(existing):
        raise PermissionError("no")

    with pytest.raises(PermissionError):
        await upsert(repo, "t1", "d", [chunk("t1", "d", 0, (1.0, 0.0))], guard=deny)

    assert await repo.get_document_unscoped("t1", "d") is None
    assert await repo.count("t1") == 0


async def test_delete_returns_chunk_count_and_removes_the_document(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "d", [chunk("t1", "d", i, (1.0, 0.0)) for i in range(3)])
    await upsert(repo, "t1", "other", [chunk("t1", "other", 0, (1.0, 0.0))])

    assert await repo.delete_document("t1", "d") == 3

    assert await repo.get_document_unscoped("t1", "d") is None
    assert await repo.count("t1") == 1
    assert [h.chunk.doc_id for h in await search(repo)] == ["other"]


async def test_delete_guard_sees_info_and_a_raising_guard_keeps_the_document(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "d", [chunk("t1", "d", i, (1.0, 0.0)) for i in range(2)])
    seen: list[DocumentInfo] = []

    def deny(info):
        seen.append(info)
        raise PermissionError("not yours")

    with pytest.raises(PermissionError):
        await repo.delete_document("t1", "d", guard=deny)

    assert seen[0].owner_user_id == "owner"
    assert await repo.count("t1") == 2
    assert await repo.get_document_unscoped("t1", "d") is not None


async def test_delete_guard_is_not_called_when_the_document_is_absent(repos):
    calls: list[DocumentInfo] = []

    assert await repos.vectors.delete_document("t1", "ghost", guard=calls.append) == 0

    assert calls == []


async def test_delete_in_another_tenant_never_calls_the_guard_or_deletes(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "d", [chunk("t1", "d", 0, (1.0, 0.0))])
    calls: list[DocumentInfo] = []

    assert await repo.delete_document("t2", "d", guard=calls.append) == 0

    assert calls == []
    assert await repo.count("t1") == 1


async def test_reclassify_changes_search_visibility_for_a_low_clearance_caller(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "d", [chunk("t1", "d", 0, (1.0, 0.0))])
    assert len(await search(repo, allowed=LOW)) == 1
    before = await repo.get_document_unscoped("t1", "d")

    updated = await repo.reclassify_document("t1", "d", Classification.RESTRICTED)

    assert updated.classification is Classification.RESTRICTED
    assert updated.updated_at >= before.updated_at
    assert (updated.owner_user_id, updated.created_at) == (before.owner_user_id, before.created_at)
    assert await search(repo, allowed=LOW) == []
    assert len(await search(repo, allowed=ALL)) == 1
    assert (await repo.get_document_unscoped("t1", "d")) == updated
    await repo.reclassify_document("t1", "d", Classification.PUBLIC)
    assert len(await search(repo, allowed=LOW)) == 1


async def test_reclassify_guard_raising_leaves_the_classification(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "d", [chunk("t1", "d", 0, (1.0, 0.0), Classification.CONFIDENTIAL)])

    def deny(info):
        raise PermissionError("no")

    with pytest.raises(PermissionError):
        await repo.reclassify_document("t1", "d", Classification.PUBLIC, guard=deny)

    assert await repo.get_document_classification("t1", "d") is Classification.CONFIDENTIAL
    assert await search(repo, allowed=LOW) == []


async def test_reclassify_absent_or_other_tenant_returns_none_without_calling_guard(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "d", [chunk("t1", "d", 0, (1.0, 0.0))])
    calls: list[DocumentInfo] = []

    assert (
        await repo.reclassify_document("t1", "ghost", Classification.RESTRICTED, guard=calls.append)
        is None
    )
    assert (
        await repo.reclassify_document("t2", "d", Classification.RESTRICTED, guard=calls.append)
        is None
    )

    assert calls == []
    assert await repo.get_document_classification("t1", "d") is Classification.PUBLIC


# --- model / dimension isolation and stale counting -------------------------------------------


async def test_same_dimension_different_model_is_never_compared(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "a", [chunk("t1", "a", 0, (1.0, 0.0), model="m1")])
    await upsert(repo, "t1", "b", [chunk("t1", "b", 0, (1.0, 0.0), model="m2")])

    assert [h.chunk.doc_id for h in await search(repo, model="m1")] == ["a"]
    assert [h.chunk.doc_id for h in await search(repo, model="m2")] == ["b"]
    assert await search(repo, model="m3") == []


async def test_count_stale_embeddings_counts_other_model_or_dimension_only(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "cur", [chunk("t1", "cur", i, (1.0, 0.0)) for i in range(2)])
    await upsert(
        repo, "t1", "oldm", [chunk("t1", "oldm", i, (1.0, 0.0), model="m0") for i in range(3)]
    )
    await upsert(repo, "t1", "oldd", [chunk("t1", "oldd", 0, (1.0, 0.0, 0.0))])

    stale = await repos.vectors.count_stale_embeddings(
        "t1", embedding_model=MODEL, embedding_dim=2, scope=scope_allowing("t1", ALL)
    )

    assert stale == 4


async def test_count_stale_embeddings_ignores_unreadable_documents_and_other_tenants(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "open", [chunk("t1", "open", 0, (1.0, 0.0), model="m0")])
    await upsert(
        repo,
        "t1",
        "secret",
        [
            chunk("t1", "secret", i, (1.0, 0.0), Classification.RESTRICTED, model="m0")
            for i in range(5)
        ],
    )
    await upsert(repo, "t2", "theirs", [chunk("t2", "theirs", 0, (1.0, 0.0), model="m0")])

    kwargs = {"embedding_model": MODEL, "embedding_dim": 2}
    assert await repo.count_stale_embeddings("t1", scope=scope_allowing("t1", LOW), **kwargs) == 1
    assert await repo.count_stale_embeddings("t1", scope=scope_allowing("t1", ALL), **kwargs) == 6
    assert (
        await repo.count_stale_embeddings("nobody", scope=scope_allowing("nobody", ALL), **kwargs)
        == 0
    )


# --- numeric parity ---------------------------------------------------------------------------


async def test_scores_equal_numpy_cosine_within_float4_tolerance(repos):
    repo = repos.vectors
    rng = np.random.default_rng(7)
    vectors = rng.normal(size=(12, 16))
    await upsert(
        repo, "t1", "d", [chunk("t1", "d", i, tuple(vectors[i])) for i in range(len(vectors))]
    )
    query = rng.normal(size=16)

    hits = await search(repo, query=tuple(query), top_k=12)

    assert len(hits) == 12
    for hit in hits:
        index = int(hit.chunk.chunk_id.split("#")[1])
        expected = float(
            vectors[index] @ query / (np.linalg.norm(vectors[index]) * np.linalg.norm(query))
        )
        assert hit.score == pytest.approx(expected, abs=1e-5)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


async def test_exactly_representable_embeddings_round_trip_exactly(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "d", [chunk("t1", "d", 0, (0.0, 0.5, 1.0, -0.5))])

    (hit,) = await search(repo, query=(0.0, 0.5, 1.0, -0.5))

    assert hit.chunk.embedding == (0.0, 0.5, 1.0, -0.5)
    assert hit.score == pytest.approx(1.0, abs=1e-6)


async def test_arbitrary_embeddings_round_trip_within_float32_precision(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "d", [chunk("t1", "d", 0, (0.1, 0.2, 0.3))])

    (hit,) = await search(repo, query=(0.1, 0.2, 0.3))

    assert hit.chunk.embedding == pytest.approx((0.1, 0.2, 0.3), abs=1e-6)


async def test_count_is_per_tenant(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "a", [chunk("t1", "a", i, (1.0, 0.0)) for i in range(3)])
    await upsert(repo, "t2", "b", [chunk("t2", "b", 0, (1.0, 0.0))])

    assert (await repo.count("t1"), await repo.count("t2"), await repo.count("t3")) == (3, 1, 0)


async def warm_pool(repos) -> None:
    """Open every pooled connection first: a cold pool connects lazily (milliseconds), which lets
    the first task finish before the others start and hides the race this test exists to catch."""
    if repos.db is None:
        return
    pool_size = repos.db.pool.max_size

    async def hold() -> None:
        async with repos.db.global_tx() as cur:
            await cur.execute("SELECT pg_sleep(0.2)")

    await asyncio.gather(*(hold() for _ in range(pool_size)))


# --- concurrency: the guard is atomic with the write ------------------------------------------


async def test_eight_way_first_upload_race_has_exactly_one_winner(repos):
    repo = repos.vectors
    await warm_pool(repos)
    owners = [f"owner-{i}" for i in range(8)]

    def make_guard(me: str):
        def guard(existing: DocumentInfo | None) -> None:
            if existing is not None and existing.owner_user_id != me:
                raise PermissionError(me)

        return guard

    async def attempt(me: str):
        return await upsert(
            repo,
            "t1",
            "contested",
            [chunk("t1", "contested", 0, (1.0, 0.0))],
            owner_user_id=me,
            guard=make_guard(me),
        )

    results = await asyncio.gather(*(attempt(o) for o in owners), return_exceptions=True)

    winners = [o for o, r in zip(owners, results, strict=True) if r == 1]
    losers = [r for r in results if r != 1]
    assert len(winners) == 1
    assert len(losers) == 7
    assert all(type(r) is PermissionError for r in losers)
    assert (await repo.get_document_unscoped("t1", "contested")).owner_user_id == winners[0]
    assert await repo.count("t1") == 1


async def test_eight_way_declassify_race_never_lowers_the_classification(repos):
    """Guard: a replacement may never lower the classification. Under the lock the outcome is
    order-independent: the final classification is the highest one any task wrote."""
    repo = repos.vectors
    await warm_pool(repos)
    await upsert(repo, "t1", "d", [chunk("t1", "d", 0, (1.0, 0.0), Classification.PUBLIC)])
    ladder = [
        Classification.INTERNAL,
        Classification.RESTRICTED,
        Classification.CONFIDENTIAL,
        Classification.INTERNAL,
        Classification.RESTRICTED,
        Classification.PUBLIC,
        Classification.CONFIDENTIAL,
        Classification.INTERNAL,
    ]

    def make_guard(new: Classification):
        def guard(existing: DocumentInfo | None) -> None:
            if existing is not None and new.rank < existing.classification.rank:
                raise PermissionError("declassification refused")

        return guard

    async def attempt(new: Classification):
        return await upsert(
            repo, "t1", "d", [chunk("t1", "d", 0, (1.0, 0.0), new)], guard=make_guard(new)
        )

    results = await asyncio.gather(*(attempt(c) for c in ladder), return_exceptions=True)

    assert all(r == 1 or type(r) is PermissionError for r in results)
    assert await repo.get_document_classification("t1", "d") is Classification.RESTRICTED
    assert await repo.count("t1") == 1
    assert len(await search(repo, allowed=LOW)) == 0


# --- the stale flag follows read visibility, on both backends --------------------------------


async def test_retrieval_flags_partial_staleness_over_readable_documents_only(repos):
    """retrieve_with_diagnostics over the real repository (RLS-bound on Postgres): hits and a
    stale document of the caller's own tenant and clearance flag; hidden or foreign ones do not."""
    from rag_harness_service.core.resilience import BreakerRegistry
    from rag_harness_service.core.security.identity import Identity
    from rag_harness_service.gateway.embeddings import embedding_identity
    from rag_harness_service.harness.context import HarnessDeps
    from rag_harness_service.harness.retrieval import retrieve_with_diagnostics
    from rag_harness_service.harness.skills.loader import FileSkillLoader
    from tests.fakes import FakeModelProvider, HashingEmbeddings, make_settings

    settings = make_settings()
    identity_string = embedding_identity(settings.embedding_spec)
    embeddings = HashingEmbeddings(4)
    provider = FakeModelProvider(embeddings=embeddings)
    deps = HarnessDeps(
        settings=settings,
        vectors=repos.vectors,
        models=provider,
        breakers=BreakerRegistry(failure_threshold=5, reset_timeout_s=30.0),
        skills=FileSkillLoader(),
        policy=default_engine(),
    )
    vector = embeddings._vec("alpha")
    repo = repos.vectors
    await upsert(repo, "t1", "cur", [chunk("t1", "cur", 0, vector, model=identity_string)])
    await upsert(repo, "t1", "old", [chunk("t1", "old", 0, vector, model="m0")])
    secret = [
        chunk("t1", "sec", i, vector, Classification.RESTRICTED, model="m0") for i in range(5)
    ]
    await upsert(repo, "t1", "sec", secret)
    await upsert(repo, "t2", "theirs", [chunk("t2", "theirs", 0, vector, model="m0")])
    await upsert(repo, "t3", "oc", [chunk("t3", "oc", 0, vector, model=identity_string)])

    def caller(tenant, clearance):
        return Identity(tenant_id=tenant, user_id="someone-else", clearance=clearance)

    async def run(tenant, clearance):
        return await retrieve_with_diagnostics(deps, caller(tenant, clearance), "alpha", top_k=5)

    low = await run("t1", Classification.INTERNAL)
    high = await run("t1", Classification.RESTRICTED)
    foreign = await run("t3", Classification.RESTRICTED)

    assert [c["doc_id"] for c in low.chunks] == ["cur"] and low.stale_embedding_chunks == 1
    assert high.stale_embedding_chunks == 6
    assert foreign.chunks and foreign.stale_embedding_chunks == 0  # t1 and t2 stale: invisible
