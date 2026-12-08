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


async def test_stale_chunks_are_not_counted_when_hits_exist(stack_factory):
    stack = stack_factory()
    await stack.seed("current", DOC_TEXT)
    await seed_old(stack, "old")

    result = await retrieve_with_diagnostics(stack.deps, make_identity(), DOC_TEXT, top_k=3)

    assert [chunk["doc_id"] for chunk in result.chunks] == ["current"]
    assert result.stale_embedding_chunks == 0
    response = await stack.service.query(make_identity(), ask())
    assert STALE not in response.execution_modes
    assert "retrieval" in response.execution_modes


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
