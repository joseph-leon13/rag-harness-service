"""retrieval_stale_embeddings: an empty retrieval caused by documents embedded with another model
or dimension is flagged, counted over documents the caller can READ only (no existence oracle),
and only when the search came back empty."""

import hashlib
import logging

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.harness.retrieval import retrieve_with_diagnostics
from rag_harness_service.models.domain import ChunkRecord
from rag_harness_service.schemas.rag import QueryRequest
from tests.harness.conftest import (
    DOC_TEXT,
    HIGH_CONFIDENCE_QUESTION,
    make_identity,
)

STALE = "retrieval_stale_embeddings"


def ask(thread_id: str = "th"):
    return QueryRequest(question=HIGH_CONFIDENCE_QUESTION, thread_id=thread_id)


async def seed_old(
    stack,
    doc_id: str,
    *,
    model: str = "old/model",
    tenant_id: str = "tenant-a",
    classification: Classification = Classification.INTERNAL,
    chunks: int = 1,
    dim: int | None = None,
) -> None:
    vector = tuple(stack.embeddings._vec(DOC_TEXT))
    if dim is not None:
        vector = vector[:dim]
    await stack.vectors.upsert_document(
        tenant_id,
        doc_id,
        [
            ChunkRecord(
                tenant_id=tenant_id,
                doc_id=doc_id,
                chunk_id=f"{doc_id}#{index:05d}",
                text=DOC_TEXT,
                embedding=vector,
                classification=classification,
                embedding_model=model,
            )
            for index in range(chunks)
        ],
        owner_user_id="user-1",
        source_name=f"{doc_id}.txt",
    )


async def test_readable_stale_chunks_set_the_flag_alongside_retrieval_empty(stack_factory):
    stack = stack_factory()
    await seed_old(stack, "old")

    response = await stack.service.query(make_identity(), ask())

    assert "retrieval_empty" in response.execution_modes
    assert STALE in response.execution_modes
    assert response.retrieved_doc_ids == []


async def test_unreadable_stale_chunks_do_not_set_the_flag(stack_factory):
    stack = stack_factory()
    await seed_old(stack, "old-secret", classification=Classification.RESTRICTED)

    response = await stack.service.query(make_identity(clearance=Classification.INTERNAL), ask())

    assert "retrieval_empty" in response.execution_modes
    assert STALE not in response.execution_modes


async def test_the_flag_follows_clearance_not_the_document(stack_factory):
    stack = stack_factory()
    await seed_old(stack, "old-secret", classification=Classification.RESTRICTED)

    response = await stack.service.query(
        make_identity(clearance=Classification.RESTRICTED), ask("th2")
    )

    assert STALE in response.execution_modes


async def test_another_tenants_stale_chunks_do_not_set_the_flag(stack_factory):
    stack = stack_factory()
    await seed_old(stack, "old", tenant_id="tenant-b")

    response = await stack.service.query(make_identity(tenant_id="tenant-a"), ask())

    assert STALE not in response.execution_modes


async def test_a_dimension_mismatch_counts_as_stale_even_with_the_same_model(stack_factory):
    stack = stack_factory()
    await seed_old(stack, "short", model="embed", dim=8)

    result = await retrieve_with_diagnostics(stack.deps, make_identity(), "alpha", top_k=3)

    assert result.chunks == []
    assert result.stale_embedding_chunks == 1


async def test_nothing_is_flagged_for_an_empty_store(stack_factory):
    stack = stack_factory()

    response = await stack.service.query(make_identity(), ask())

    assert "retrieval_empty" in response.execution_modes
    assert STALE not in response.execution_modes


async def test_stale_count_is_chunks_in_readable_documents_only(stack_factory):
    stack = stack_factory()
    await seed_old(stack, "a", chunks=2)
    await seed_old(stack, "b", chunks=3, model="older/model")
    await seed_old(stack, "hidden", chunks=5, classification=Classification.RESTRICTED)

    result = await retrieve_with_diagnostics(stack.deps, make_identity(), "alpha", top_k=3)

    assert result.stale_embedding_chunks == 5


async def test_partial_staleness_is_flagged_even_when_other_hits_come_back(stack_factory):
    stack = stack_factory()
    await stack.seed("current", DOC_TEXT)
    await seed_old(stack, "old", chunks=2)

    result = await retrieve_with_diagnostics(stack.deps, make_identity(), DOC_TEXT, top_k=3)

    assert [chunk["doc_id"] for chunk in result.chunks] == ["current"]  # never mixed in
    assert result.stale_embedding_chunks == 2
    response = await stack.service.query(make_identity(), ask())
    assert STALE in response.execution_modes
    assert "retrieval" in response.execution_modes
    assert "retrieval_empty" not in response.execution_modes
    assert response.retrieved_doc_ids == ["current"]


async def test_every_retrieval_asks_for_the_stale_count_whatever_the_hits(stack_factory):
    # no branch on what exists: one count call per retrieval, with hits and without
    stack = stack_factory()
    calls: list[str] = []
    original = stack.vectors.count_stale_embeddings

    async def spy(tenant_id, **kwargs):
        calls.append(tenant_id)
        return await original(tenant_id, **kwargs)

    stack.vectors.count_stale_embeddings = spy
    await retrieve_with_diagnostics(stack.deps, make_identity(), "alpha", top_k=3)  # no hits
    await stack.seed("current", DOC_TEXT)
    await retrieve_with_diagnostics(stack.deps, make_identity(), DOC_TEXT, top_k=3)  # hits

    assert calls == ["tenant-a", "tenant-a"]


# ---- no leak: the flag follows what the caller may READ, exactly like the search -------------


async def stale_count(stack, identity) -> int:
    result = await retrieve_with_diagnostics(stack.deps, identity, DOC_TEXT, top_k=3)
    return result.stale_embedding_chunks


async def test_another_tenants_stale_documents_set_no_flag_even_with_hits(stack_factory):
    stack = stack_factory()
    await stack.seed("b-current", DOC_TEXT, tenant_id="tenant-b")
    await seed_old(stack, "a-old", tenant_id="tenant-a", chunks=3)

    b_result = await retrieve_with_diagnostics(
        stack.deps, make_identity(tenant_id="tenant-b"), DOC_TEXT, top_k=3
    )
    a_result = await retrieve_with_diagnostics(
        stack.deps, make_identity(tenant_id="tenant-a"), DOC_TEXT, top_k=3
    )

    assert b_result.chunks and b_result.stale_embedding_chunks == 0
    assert a_result.stale_embedding_chunks == 3


async def test_a_stale_document_above_the_clearance_sets_no_flag_even_with_hits(stack_factory):
    stack = stack_factory()
    await stack.seed("current", DOC_TEXT)
    await seed_old(stack, "hidden", classification=Classification.RESTRICTED, chunks=4)

    low = make_identity(clearance=Classification.INTERNAL)
    high = make_identity(clearance=Classification.RESTRICTED)

    assert await stale_count(stack, low) == 0
    assert STALE not in (await stack.service.query(low, ask())).execution_modes
    assert await stale_count(stack, high) == 4
    assert STALE in (await stack.service.query(high, ask("th-high"))).execution_modes


async def test_stale_visibility_ignores_ownership_exactly_as_search_does(stack_factory):
    # Reads are governed by classification alone (services/document_policy): another user's
    # document of a readable classification is searchable, so its staleness is visible too.
    stack = stack_factory()
    await stack.seed("current", DOC_TEXT)
    await seed_old(stack, "theirs", chunks=2)  # owner_user_id is "user-1"
    other_user = make_identity(user_id="user-2")

    result = await retrieve_with_diagnostics(stack.deps, other_user, DOC_TEXT, top_k=3)

    assert result.stale_embedding_chunks == 2
    assert {c["doc_id"] for c in result.chunks} == {"current"}


async def test_a_readable_stale_document_sets_the_flag_with_and_without_hits(stack_factory):
    stack = stack_factory()
    await seed_old(stack, "old")
    assert await stale_count(stack, make_identity()) == 1  # no hits
    await stack.seed("current", DOC_TEXT)
    assert await stale_count(stack, make_identity()) == 1  # with hits


async def test_warning_names_tenant_model_and_count_but_no_document_text(stack_factory, caplog):
    # a document prefix makes the identity differ from the bare alias, so the log line can only
    # be right if it is built from embedding_identity(spec)
    stack = stack_factory(embedding_document_prefix="passage: ")
    await seed_old(stack, "old", chunks=2)

    with caplog.at_level(logging.WARNING, logger="rag_harness_service.harness.agents"):
        await stack.service.query(make_identity(), ask())

    records = [r for r in caplog.records if "another embedding" in r.getMessage()]
    assert len(records) == 1
    message = records[0].getMessage()
    assert "tenant=tenant-a" in message
    digest = hashlib.sha256(b"passage: ").hexdigest()[:12]
    assert f"model=embed|doc={digest})" in message
    assert "2 readable chunk" in message
    assert DOC_TEXT not in message
    assert "old" not in message.replace("another", "")  # no doc ids either


async def test_no_warning_without_stale_chunks(stack_factory, caplog):
    stack = stack_factory()

    with caplog.at_level(logging.WARNING, logger="rag_harness_service.harness.agents"):
        await stack.service.query(make_identity(), ask())

    assert not [r for r in caplog.records if "another embedding" in r.getMessage()]


async def test_flag_is_recorded_on_the_trace(stack_factory):
    stack = stack_factory()
    await seed_old(stack, "old")

    response = await stack.service.query(make_identity(), ask())

    record = await stack.traces.get("tenant-a", response.trace_id)
    assert STALE in record.execution_modes
