"""The hybrid pipeline on real Postgres: row-level security, clearance, collapse, scores."""

import pytest

from rag_harness_service.core.resilience import BreakerRegistry
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.domain_profile.loader import load_profile
from rag_harness_service.gateway.embeddings import embedding_identity
from rag_harness_service.models.domain import JobStatus
from rag_harness_service.repositories.postgres.database import PostgresDatabase
from rag_harness_service.repositories.postgres.jobs import PostgresJobRepository
from rag_harness_service.repositories.postgres.uploads import PostgresBlobStore
from rag_harness_service.repositories.postgres.vector import PostgresVectorRepository
from rag_harness_service.retrieval.config import RetrievalConfig
from rag_harness_service.retrieval.contracts import STAGE_ORDER, RetrievalRequest
from rag_harness_service.retrieval.deps import RetrievalDeps
from rag_harness_service.retrieval.pipeline import run_retrieval
from rag_harness_service.services.ingestion import IngestionService
from tests.authzhelpers import default_engine, scope_allowing
from tests.fakes import FakeModelProvider, HashingEmbeddings, make_settings
from tests.pgtest import PgUrls

pytestmark = pytest.mark.postgres

ALICE = Identity(tenant_id="svc", user_id="alice", clearance=Classification.CONFIDENTIAL)
EVE = Identity(tenant_id="other", user_id="eve", clearance=Classification.CONFIDENTIAL)
CSV = (
    b"entity_id,notes,bin_location\n"
    b'E1333,"hex compressor, large",A-80-27\n'
    b'E1334,"flat washer",B-11-02\n'
)
HIDDEN = b"The confidential compressor E1333 bin A-80-27 is the secret one."
OTHER = b"Other tenant compressor E1333 bin A-80-27 hex."
PUBLIC = b"The hex compressor E1333 is documented here for everybody."
LOW = frozenset({Classification.PUBLIC, Classification.INTERNAL})
FULL = RetrievalConfig(lexical=True, identifier=True)
QUESTIONS = ("E1333", "hex compressor", "washer B-11-02 compressor")


async def test_hybrid_retrieval_over_postgres_respects_tenant_clearance_and_scores(
    pg_clean: PgUrls, pg_db: PostgresDatabase
) -> None:
    settings = make_settings(chunk_size=300, chunk_overlap=30)
    profile = load_profile("builtin:tech_docs", chunk_size=300, chunk_overlap=30)
    vectors = PostgresVectorRepository(pg_db)
    embeddings = HashingEmbeddings()
    models = FakeModelProvider(embeddings=embeddings)
    breakers = BreakerRegistry(failure_threshold=5, reset_timeout_s=30)
    service = IngestionService(
        policy=default_engine(),
        settings=settings,
        vectors=vectors,
        jobs=PostgresJobRepository(pg_db),
        blobs=PostgresBlobStore(pg_db),
        models=models,
        breakers=breakers,
        profile=profile,
    )
    for who, name, content, doc_id, level in (
        (ALICE, "parts.csv", CSV, "csv1", Classification.INTERNAL),
        (ALICE, "hidden.txt", HIDDEN, "hidden1", Classification.CONFIDENTIAL),
        (ALICE, "public.txt", PUBLIC, "pub1", Classification.PUBLIC),
        (EVE, "other.txt", OTHER, "other1", Classification.PUBLIC),
    ):
        job = await service.submit(
            who, filename=name, content=content, classification=level, doc_id=doc_id
        )
        await service.wait_idle()
        assert (await service.get_job(who, job.job_id)).status is JobStatus.COMPLETED
    deps = RetrievalDeps(
        settings=settings, vectors=vectors, models=models, breakers=breakers, profile=profile
    )

    async def run(question: str, *, tenant: str = "svc", allowed=frozenset(Classification)):
        return await run_retrieval(
            deps,
            RetrievalRequest(
                tenant_id=tenant,
                scope=scope_allowing(tenant, allowed),
                question=question,
                top_k=10,
                config=FULL,
                strict=True,
            ),
        )

    seen_with_clearance: set[str] = set()
    for question in QUESTIONS:
        low = await run(question, allowed=LOW)
        full = await run(question)
        for outcome in (low, full):
            ids = {chunk["doc_id"] for chunk in outcome.chunks}
            assert "other1" not in ids, "another tenant's document must never be returned"
            assert tuple(t.stage for t in outcome.diagnostics.stages) == STAGE_ORDER
            assert outcome.diagnostics.permission_violations == 0
            assert outcome.diagnostics.degraded_legs == ()
        assert "hidden1" not in {c["doc_id"] for c in low.chunks}
        seen_with_clearance |= {c["doc_id"] for c in full.chunks}

        dense = {
            hit.chunk.chunk_id: hit.score
            for hit in await vectors.search(
                "svc",
                embeddings.embed_query(question),
                embedding_model=embedding_identity(settings.embedding_spec),
                scope=scope_allowing("svc", frozenset(Classification)),
                top_k=50,
            )
        }
        for chunk in full.chunks:
            assert chunk["score"] == pytest.approx(dense[chunk["chunk_id"]])
            assert chunk["fused_score"] > 0 and chunk["legs"]
        assert full.confidence == pytest.approx(max(c["score"] for c in full.chunks))
    assert "hidden1" in seen_with_clearance, "non-vacuous: full clearance does see the document"

    own = await run("E1333", tenant="other", allowed=LOW)
    assert {c["doc_id"] for c in own.chunks} == {"other1"}  # non-vacuous for the tenant check

    collapsed = await run("washer B-11-02 compressor A-80-27")
    parents = [c for c in collapsed.chunks if c["doc_id"] == "csv1"]
    assert len(parents) == 1 and parents[0]["parent_id"] == "t000p000"
    assert "A-80-27" in parents[0]["text"] and "B-11-02" in parents[0]["text"]
