"""A profile-aware ingest on Postgres, end to end: table chunking, postings, parents and stamps."""

import pytest

from rag_harness_service.core.resilience import BreakerRegistry
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.domain_profile.loader import load_profile
from rag_harness_service.gateway.embeddings import embedding_identity
from rag_harness_service.models.domain import JobStatus
from rag_harness_service.repositories.base import Bm25Params
from rag_harness_service.repositories.postgres.database import PostgresDatabase
from rag_harness_service.repositories.postgres.jobs import PostgresJobRepository
from rag_harness_service.repositories.postgres.uploads import PostgresBlobStore
from rag_harness_service.repositories.postgres.vector import PostgresVectorRepository
from rag_harness_service.retrieval.lexical.analyzer import ProfileAnalyzer
from rag_harness_service.services.ingestion import IngestionService
from tests.authzhelpers import default_engine, scope_allowing
from tests.fakes import FakeModelProvider, HashingEmbeddings, make_settings
from tests.pgtest import PgUrls

pytestmark = pytest.mark.postgres

ALICE = Identity(tenant_id="svc", user_id="alice", clearance=Classification.CONFIDENTIAL)
ALL = frozenset(Classification)
CSV = (
    b"entity_id,notes,bin_location\n"
    b'E1333,"hex compressor, large",A-80-27\n'
    b'E1334,"flat washer\nsecond line",B-11-02\n'
)
MARKDOWN = (
    b"# Parts\n\n| part | bin |\n| --- | --- |\n| hex bolt | F-60-75 |\n| flat nut | G-12-03 |\n"
)


async def test_a_profile_ingest_stores_searchable_table_chunks_parents_and_stamps(
    pg_clean: PgUrls, pg_db: PostgresDatabase
) -> None:
    settings = make_settings(chunk_size=300, chunk_overlap=30)
    profile = load_profile("builtin:tech_docs", chunk_size=300, chunk_overlap=30)
    analyzer = ProfileAnalyzer.from_loaded(profile)
    vectors = PostgresVectorRepository(pg_db)
    service = IngestionService(
        policy=default_engine(),
        settings=settings,
        vectors=vectors,
        jobs=PostgresJobRepository(pg_db),
        blobs=PostgresBlobStore(pg_db),
        models=FakeModelProvider(embeddings=HashingEmbeddings()),
        breakers=BreakerRegistry(failure_threshold=5, reset_timeout_s=30),
        profile=profile,
    )
    for filename, content, doc_id in (("parts.csv", CSV, "csv1"), ("parts.md", MARKDOWN, "md1")):
        job = await service.submit(
            ALICE,
            filename=filename,
            content=content,
            classification=Classification.INTERNAL,
            doc_id=doc_id,
        )
        await service.wait_idle()
        assert (await service.get_job(ALICE, job.job_id)).status is JobStatus.COMPLETED

    model = embedding_identity(settings.embedding_spec)

    async def lexical(text: str):
        return await vectors.search_lexical(
            "svc",
            analyzer.query_terms(text),
            analyzer_version=profile.analyzer_version,
            embedding_model=model,
            query_embedding=HashingEmbeddings().embed_query(text),
            scope=scope_allowing("svc", ALL),
            top_k=10,
            params=Bm25Params(k1=1.2, b=0.75),
        )

    csv_hits = await lexical("A-80-27")
    assert [hit.chunk.doc_id for hit in csv_hits][:1] == ["csv1"]
    assert csv_hits[0].chunk.text == (
        "| entity_id | notes | bin_location |\n| --- | --- | --- |\n"
        "| E1333 | hex compressor, large | A-80-27 |"
    )
    assert csv_hits[0].chunk.parent_id is not None
    washer = await lexical("washer")
    assert "flat washer second line" in washer[0].chunk.text  # quoted newline stays one cell

    md_hits = await lexical("F-60-75")
    assert [hit.chunk.doc_id for hit in md_hits][:1] == ["md1"]
    assert md_hits[0].chunk.text == "| part | bin |\n| --- | --- |\n| hex bolt | F-60-75 |"
    parent_id = md_hits[0].chunk.parent_id
    assert parent_id is not None

    by_identifier = await vectors.search_identifiers(
        "svc",
        list(analyzer.query_identifiers("E1333")),
        analyzer_version=profile.analyzer_version,
        embedding_model=model,
        query_embedding=HashingEmbeddings().embed_query("E1333"),
        scope=scope_allowing("svc", ALL),
        top_k=5,
    )
    assert [hit.chunk.doc_id for hit in by_identifier] == ["csv1"]
    assert "E1333" in by_identifier[0].chunk.text

    parents = await vectors.get_parent_blocks(
        "svc", [("md1", parent_id)], scope=scope_allowing("svc", ALL)
    )
    assert "G-12-03" in parents[("md1", parent_id)]  # the whole table, not the one row

    for doc_id in ("csv1", "md1"):
        info = await vectors.get_document_unscoped("svc", doc_id)
        assert info.analyzer_version == profile.analyzer_version
        assert info.chunker_version == profile.chunker_version
