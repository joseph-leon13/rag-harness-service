"""One indexing path: the ingestion service and the eval runner store the same chunks."""

import pytest

from rag_harness_service.core.exceptions import IngestionError, UpstreamModelError
from rag_harness_service.core.resilience import BreakerRegistry
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.gateway.embeddings import embedding_identity
from rag_harness_service.models.domain import JobStatus
from rag_harness_service.pipelines.ingestion.indexing import index_document
from rag_harness_service.repositories.memory import (
    InMemoryBlobStore,
    InMemoryJobRepository,
    InMemoryVectorRepository,
)
from rag_harness_service.services.ingestion import IngestionService
from tests.authzhelpers import default_engine, scope_allowing
from tests.fakes import FakeModelProvider, HashingEmbeddings, make_settings

TEXT = "Alpha beta gamma. " * 120  # several chunks at chunk_size 1000
ALICE = Identity(tenant_id="svc", user_id="alice", clearance=Classification.CONFIDENTIAL)


class BrokenEmbeddings(HashingEmbeddings):
    def embed_documents(self, texts):
        raise RuntimeError("upstream exploded")


async def test_the_service_and_the_runner_store_identical_chunks():
    settings = make_settings(chunk_size=300, chunk_overlap=30)
    models = FakeModelProvider()
    blobs = InMemoryBlobStore()
    jobs = InMemoryJobRepository(uploads=blobs)
    vectors = InMemoryVectorRepository(jobs=jobs)
    service = IngestionService(
        policy=default_engine(),
        settings=settings,
        vectors=vectors,
        jobs=jobs,
        blobs=blobs,
        models=models,
        breakers=BreakerRegistry(failure_threshold=5, reset_timeout_s=30),
    )
    job = await service.submit(
        ALICE,
        filename="doc.txt",
        content=TEXT.encode(),
        classification=Classification.INTERNAL,
        doc_id="d1",
    )
    await service.wait_idle()
    assert (await service.get_job(ALICE, job.job_id)).status is JobStatus.COMPLETED

    written = await index_document(
        settings=settings,
        models=models,
        vectors=vectors,
        tenant_id="runner",
        doc_id="d1",
        text=TEXT,
        source_name="doc.txt",
        classification=Classification.INTERNAL,
        owner_user_id="alice",
        metadata={},
        embedding_model=embedding_identity(settings.embedding_spec),
    )

    query = HashingEmbeddings().embed_query("alpha beta")
    allowed = frozenset(Classification)
    kwargs = dict(embedding_model="embed", top_k=50)
    from_service = await vectors.search(
        "svc", query, scope=scope_allowing("svc", allowed), **kwargs
    )
    from_runner = await vectors.search(
        "runner", query, scope=scope_allowing("runner", allowed), **kwargs
    )
    assert written == len(from_runner) > 1
    assert [(h.chunk.chunk_id, h.chunk.text, h.chunk.embedding, h.score) for h in from_runner] == [
        (h.chunk.chunk_id, h.chunk.text, h.chunk.embedding, h.score) for h in from_service
    ]
    assert [dict(h.chunk.metadata) for h in from_runner] == [
        dict(h.chunk.metadata) for h in from_service
    ]
    assert from_runner[0].chunk.classification is Classification.INTERNAL


async def test_blank_text_is_refused_with_the_services_message():
    with pytest.raises(IngestionError, match="no text could be extracted from the document"):
        await index_document(
            settings=make_settings(),
            models=FakeModelProvider(),
            vectors=InMemoryVectorRepository(),
            tenant_id="t",
            doc_id="d",
            text="  \n ",
            source_name="d.txt",
            classification=Classification.PUBLIC,
            owner_user_id="u",
            metadata={},
            embedding_model="embed",
        )


async def test_an_embedding_failure_is_classified_and_nothing_is_stored():
    vectors = InMemoryVectorRepository()
    with pytest.raises(UpstreamModelError):
        await index_document(
            settings=make_settings(),
            models=FakeModelProvider(embeddings=BrokenEmbeddings()),
            vectors=vectors,
            tenant_id="t",
            doc_id="d",
            text=TEXT,
            source_name="d.txt",
            classification=Classification.PUBLIC,
            owner_user_id="u",
            metadata={},
            embedding_model="embed",
        )
    assert await vectors.count("t") == 0


async def test_the_replace_guard_runs_before_anything_changes():
    vectors = InMemoryVectorRepository()

    def refuse(existing):
        raise PermissionError("no replacement")

    with pytest.raises(PermissionError):
        await index_document(
            settings=make_settings(),
            models=FakeModelProvider(),
            vectors=vectors,
            tenant_id="t",
            doc_id="d",
            text=TEXT,
            source_name="d.txt",
            classification=Classification.PUBLIC,
            owner_user_id="u",
            metadata={},
            embedding_model="embed",
            guard=refuse,
        )
    assert await vectors.count("t") == 0
