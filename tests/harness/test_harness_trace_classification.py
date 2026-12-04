"""TraceRecord.max_classification is the highest classification among the retrieved chunks, and
retrieval passes the embedding model so a stale model is never cross-scored."""

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import ChunkRecord
from rag_harness_service.schemas.rag import QueryRequest
from tests.harness.conftest import (
    DOC_TEXT,
    HIGH_CONFIDENCE_QUESTION,
    make_identity,
)


def ask(question: str = HIGH_CONFIDENCE_QUESTION, thread_id: str = "th"):
    return QueryRequest(question=question, thread_id=thread_id)


async def test_trace_records_the_highest_retrieved_classification(stack_factory):
    stack = stack_factory()
    await stack.seed("pub", DOC_TEXT, classification=Classification.PUBLIC)
    await stack.seed("sec", DOC_TEXT + " extra", classification=Classification.RESTRICTED)
    identity = make_identity(clearance=Classification.RESTRICTED)

    await stack.service.query(identity, ask())

    record = (await stack.traces.list_for_thread("tenant-a", "th"))[0]
    assert record.max_classification is Classification.RESTRICTED


async def test_trace_ignores_documents_the_caller_cannot_read(stack_factory):
    stack = stack_factory()
    await stack.seed("pub", DOC_TEXT, classification=Classification.PUBLIC)
    await stack.seed("sec", DOC_TEXT + " extra", classification=Classification.RESTRICTED)

    await stack.service.query(make_identity(clearance=Classification.INTERNAL), ask())

    record = (await stack.traces.list_for_thread("tenant-a", "th"))[0]
    assert record.max_classification is Classification.PUBLIC


async def test_trace_max_classification_is_none_when_nothing_was_retrieved(stack_factory):
    stack = stack_factory()

    await stack.service.query(make_identity(), ask())

    record = (await stack.traces.list_for_thread("tenant-a", "th"))[0]
    assert record.retrieved_chunk_ids == ()
    assert record.max_classification is None


async def test_retrieval_does_not_see_chunks_embedded_with_another_model(stack_factory):
    stack = stack_factory()
    vector = tuple(stack.embeddings._vec(DOC_TEXT))
    await stack.vectors.upsert_document(
        "tenant-a",
        "old-doc",
        [
            ChunkRecord(
                tenant_id="tenant-a",
                doc_id="old-doc",
                chunk_id="old-doc#00000",
                text=DOC_TEXT,
                embedding=vector,  # same dimension as the current model, different model id
                classification=Classification.PUBLIC,
                embedding_model="fake/old-embed",
            )
        ],
        owner_user_id="user-1",
        source_name="old.txt",
    )

    response = await stack.service.query(make_identity(), ask())

    assert response.retrieved_doc_ids == []
    assert "retrieval_empty" in response.execution_modes
