"""Profile-aware indexing and ingestion: lexical data, stamps, parents, stale counting."""

import pytest

from rag_harness_service.core.exceptions import IngestionError, UpstreamModelError
from rag_harness_service.core.resilience import BreakerRegistry
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.domain_profile.loader import load_profile
from rag_harness_service.gateway.embeddings import embedding_identity
from rag_harness_service.models.domain import JobStatus
from rag_harness_service.pipelines.ingestion.indexing import index_document
from rag_harness_service.repositories.base import Bm25Params
from rag_harness_service.repositories.memory import (
    InMemoryBlobStore,
    InMemoryJobRepository,
    InMemoryVectorRepository,
)
from rag_harness_service.retrieval.lexical.analyzer import ProfileAnalyzer
from rag_harness_service.services.ingestion import IngestionService
from tests.authzhelpers import default_engine, scope_allowing
from tests.fakes import FakeModelProvider, HashingEmbeddings, make_settings

ALICE = Identity(tenant_id="svc", user_id="alice", clearance=Classification.CONFIDENTIAL)
ALLOWED = frozenset(Classification)
CSV = (
    b"entity_id,notes,bin_location\n"
    b'E1333,"hex compressor, large",A-80-27\n'
    b'E1334,"flat washer\nsecond line",B-11-02\n'
)
MARKDOWN = (
    b"# Parts\n\n| part | bin |\n| --- | --- |\n| hex bolt | F-60-75 |\n| flat nut | G-12-03 |\n"
)


def settings(**overrides):
    return make_settings(chunk_size=300, chunk_overlap=30, **overrides)


def build_service(*, profile, embeddings=None, vectors=None, lexical_retrieval=True):
    cfg = settings(retrieval_lexical_enabled=lexical_retrieval)
    blobs = InMemoryBlobStore()
    jobs = InMemoryJobRepository(uploads=blobs)
    vectors = vectors or InMemoryVectorRepository()
    vectors._jobs = jobs  # a store reused by a second service completes that service's jobs
    service = IngestionService(
        policy=default_engine(),
        settings=cfg,
        vectors=vectors,
        jobs=jobs,
        blobs=blobs,
        models=FakeModelProvider(embeddings=embeddings) if embeddings else FakeModelProvider(),
        breakers=BreakerRegistry(failure_threshold=5, reset_timeout_s=30),
        profile=profile,
    )
    return service, vectors


def tech_profile():
    cfg = settings()
    return load_profile(
        "builtin:tech_docs", chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap
    )


def default_profile():
    cfg = settings()
    return load_profile(
        "builtin:default", chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap
    )


async def ingest(service, filename: str, content: bytes, doc_id: str = "d1"):
    job = await service.submit(
        ALICE,
        filename=filename,
        content=content,
        classification=Classification.INTERNAL,
        doc_id=doc_id,
    )
    await service.wait_idle()
    assert (await service.get_job(ALICE, job.job_id)).status is JobStatus.COMPLETED


async def lexical_hits(vectors, profile, query: str):
    analyzer = ProfileAnalyzer.from_loaded(profile)
    return await vectors.search_lexical(
        "svc",
        analyzer.query_terms(query),
        analyzer_version=profile.analyzer_version,
        embedding_model=embedding_identity(settings().embedding_spec),
        query_embedding=HashingEmbeddings().embed_query(query),
        scope=scope_allowing("svc", ALLOWED),
        top_k=10,
        params=Bm25Params(k1=1.2, b=0.75),
    )


async def test_a_csv_cell_value_is_found_by_lexical_search_after_ingest() -> None:
    profile = tech_profile()
    service, vectors = build_service(profile=profile)
    await ingest(service, "parts.csv", CSV)

    hits = await lexical_hits(vectors, profile, "A-80-27")
    assert [hit.chunk.text for hit in hits] == [
        "| entity_id | notes | bin_location |\n| --- | --- | --- |\n"
        "| E1333 | hex compressor, large | A-80-27 |"
    ]
    assert hits[0].chunk.parent_id == "t000p000"
    # the quoted newline cell stays one row of the second chunk
    washer = await lexical_hits(vectors, profile, "washer")
    assert "flat washer second line" in washer[0].chunk.text


async def test_a_markdown_table_cell_is_found_and_its_parent_is_stored() -> None:
    profile = tech_profile()
    service, vectors = build_service(profile=profile)
    await ingest(service, "parts.md", MARKDOWN)

    hits = await lexical_hits(vectors, profile, "F-60-75")
    assert [h.chunk.text for h in hits] == ["| part | bin |\n| --- | --- |\n| hex bolt | F-60-75 |"]
    parents = await vectors.get_parent_blocks(
        "svc", [("d1", hits[0].chunk.parent_id)], scope=scope_allowing("svc", ALLOWED)
    )
    assert "G-12-03" in parents[("d1", hits[0].chunk.parent_id)]  # the whole table is the parent


async def test_a_profile_always_writes_lexical_data_even_with_lexical_retrieval_off() -> None:
    profile = default_profile()
    service, vectors = build_service(profile=profile, lexical_retrieval=False)
    await ingest(service, "notes.txt", b"Alpha beta gamma. " * 80)

    hits = await lexical_hits(vectors, profile, "alpha")
    assert hits
    info = await vectors.get_document_unscoped("svc", "d1")
    assert info.analyzer_version == profile.analyzer_version
    assert info.chunker_version == profile.chunker_version


async def test_without_a_profile_nothing_lexical_is_written_and_nothing_is_stamped() -> None:
    service, vectors = build_service(profile=None)
    await ingest(service, "notes.txt", b"Alpha beta gamma. " * 80)

    info = await vectors.get_document_unscoped("svc", "d1")
    assert info.analyzer_version is None and info.chunker_version is None
    reference = default_profile()
    assert await lexical_hits(vectors, reference, "alpha") == []
    stale = await vectors.count_stale_analyzer(
        "svc",
        analyzer_version=reference.analyzer_version,
        embedding_model=embedding_identity(settings().embedding_spec),
        embedding_dim=HashingEmbeddings().dim,
        scope=scope_allowing("svc", ALLOWED),
    )
    assert stale > 0  # un-stamped chunks count as stale


async def test_a_changed_analyzer_makes_the_document_stale_and_reingest_clears_it() -> None:
    old = default_profile()
    service, vectors = build_service(profile=old)
    await ingest(service, "notes.txt", b"Alpha beta gamma. " * 80)
    new = tech_profile()
    assert new.analyzer_version != old.analyzer_version
    count = dict(
        embedding_model=embedding_identity(settings().embedding_spec),
        embedding_dim=HashingEmbeddings().dim,
        scope=scope_allowing("svc", ALLOWED),
    )

    assert (
        await vectors.count_stale_analyzer("svc", analyzer_version=old.analyzer_version, **count)
        == 0
    )
    assert await lexical_hits(vectors, new, "alpha") == []
    assert (
        await vectors.count_stale_analyzer("svc", analyzer_version=new.analyzer_version, **count)
        > 0
    )

    service_new, _ = build_service(profile=new, vectors=vectors)  # the same store, new profile
    await ingest(service_new, "notes.txt", b"Alpha beta gamma. " * 80)
    assert (
        await vectors.count_stale_analyzer("svc", analyzer_version=new.analyzer_version, **count)
        == 0
    )
    assert await lexical_hits(vectors, new, "alpha")
    info = await vectors.get_document_unscoped("svc", "d1")
    assert (info.analyzer_version, info.chunker_version) == (
        new.analyzer_version,
        new.chunker_version,
    )


async def test_stored_term_count_is_the_sum_of_term_frequencies() -> None:
    profile = tech_profile()
    cfg = settings()
    vectors = InMemoryVectorRepository()
    seen = []
    original = vectors.upsert_document

    async def spy(tenant_id, doc_id, chunks, **kwargs):
        seen.extend(chunks)
        return await original(tenant_id, doc_id, chunks, **kwargs)

    vectors.upsert_document = spy
    await index_document(
        settings=cfg,
        models=FakeModelProvider(),
        vectors=vectors,
        tenant_id="t",
        doc_id="d",
        text="Error E1042 in v2.3.1 while ticket ABC-1234 retries retries. " * 8
        + MARKDOWN.decode(),
        source_name="d.md",
        classification=Classification.PUBLIC,
        owner_user_id="u",
        metadata={},
        embedding_model="embed",
        media_type="text/markdown",
        profile=profile,
    )

    assert len(seen) > 1
    for record in seen:
        assert record.analyzer_version == profile.analyzer_version
        assert record.term_count == sum(record.terms.values()) > 0
    assert any(i.kind == "error_code" and i.value == "E1042" for r in seen for i in r.identifiers)
    assert {r.chunk_id for r in seen} == {f"d#{n:05d}" for n in range(len(seen))}


async def test_blank_text_and_embedding_failure_surface_the_same_errors_with_a_profile() -> None:
    profile = default_profile()
    common = dict(
        settings=settings(),
        vectors=InMemoryVectorRepository(),
        tenant_id="t",
        doc_id="d",
        source_name="d.txt",
        classification=Classification.PUBLIC,
        owner_user_id="u",
        metadata={},
        embedding_model="embed",
        profile=profile,
    )
    with pytest.raises(IngestionError, match="no text could be extracted"):
        await index_document(models=FakeModelProvider(), text=" \n", **common)

    class Broken(HashingEmbeddings):
        def embed_documents(self, texts):
            raise RuntimeError("boom")

    with pytest.raises(UpstreamModelError):
        await index_document(
            models=FakeModelProvider(embeddings=Broken()), text="some real text", **common
        )
    assert await common["vectors"].count("t") == 0


async def test_a_table_only_blank_markdown_still_produces_no_chunks_error() -> None:
    profile = tech_profile()
    with pytest.raises(IngestionError):
        await index_document(
            settings=settings(),
            models=FakeModelProvider(),
            vectors=InMemoryVectorRepository(),
            tenant_id="t",
            doc_id="d",
            text="\n\n  \n",
            source_name="d.csv",
            classification=Classification.PUBLIC,
            owner_user_id="u",
            metadata={},
            embedding_model="embed",
            media_type="text/csv",
            profile=profile,
        )


async def test_a_csv_with_a_field_over_the_parser_limit_still_ingests_as_plain_text() -> None:
    profile = tech_profile()
    service, vectors = build_service(profile=profile)
    oversize = ('a,b\n"' + "secretword " * 14000 + '",1\n').encode()

    await ingest(service, "big.csv", oversize)

    hits = await lexical_hits(vectors, profile, "secretword")
    assert hits and all(hit.chunk.parent_id is None for hit in hits)
    assert not any(hit.chunk.text.startswith("| a |") for hit in hits)
