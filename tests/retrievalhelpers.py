"""Shared helpers of the retrieval pipeline tests: a real ingestion service (tech_docs profile) over
the in-memory repository, a pipeline request builder, and the cosine the fake embeddings give."""

from dataclasses import dataclass

import numpy as np

from rag_harness_service.core.resilience import BreakerRegistry
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.domain_profile.loader import load_profile
from rag_harness_service.domain_profile.schema import LoadedProfile
from rag_harness_service.models.domain import JobStatus
from rag_harness_service.repositories.memory import (
    InMemoryBlobStore,
    InMemoryJobRepository,
    InMemoryVectorRepository,
)
from rag_harness_service.retrieval.config import BASELINE_DENSE, RetrievalConfig
from rag_harness_service.retrieval.contracts import RetrievalOutcome, RetrievalRequest
from rag_harness_service.retrieval.deps import RetrievalDeps
from rag_harness_service.retrieval.pipeline import run_retrieval
from rag_harness_service.services.ingestion import IngestionService
from tests.authzhelpers import default_engine, scope_allowing
from tests.fakes import FakeModelProvider, HashingEmbeddings, make_settings

TENANT = "svc"
EVERYTHING = frozenset(Classification)
ALICE = Identity(tenant_id=TENANT, user_id="alice", clearance=Classification.RESTRICTED)


def tech_profile(**settings_overrides) -> LoadedProfile:
    cfg = make_settings(**settings_overrides)
    return load_profile(
        "builtin:tech_docs", chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap
    )


@dataclass
class Env:
    deps: RetrievalDeps
    vectors: InMemoryVectorRepository
    ingestion: IngestionService
    embeddings: HashingEmbeddings

    async def ingest(
        self,
        doc_id: str,
        content: str | bytes,
        *,
        filename: str | None = None,
        classification: Classification = Classification.INTERNAL,
    ) -> None:
        data = content.encode() if isinstance(content, str) else content
        job = await self.ingestion.submit(
            ALICE,
            filename=filename or f"{doc_id}.txt",
            content=data,
            classification=classification,
            doc_id=doc_id,
        )
        await self.ingestion.wait_idle()
        assert (await self.ingestion.get_job(ALICE, job.job_id)).status is JobStatus.COMPLETED

    def request(
        self,
        question: str,
        config: RetrievalConfig = BASELINE_DENSE,
        *,
        top_k: int = 5,
        allowed: frozenset[Classification] = EVERYTHING,
        tenant: str = TENANT,
        **kwargs,
    ) -> RetrievalRequest:
        return RetrievalRequest(
            tenant_id=tenant,
            scope=scope_allowing(tenant, allowed),
            question=question,
            top_k=top_k,
            config=config,
            **kwargs,
        )

    async def run(self, question: str, config: RetrievalConfig = BASELINE_DENSE, **kwargs):
        outcome: RetrievalOutcome = await run_retrieval(
            self.deps, self.request(question, config, **kwargs)
        )
        return outcome

    def cosine(self, left: str, right: str) -> float:
        return float(np.dot(self.embeddings._vec(left), self.embeddings._vec(right)))


def build_env(*, with_profile: bool = True, **settings_overrides) -> Env:
    settings = make_settings(chunk_size=300, chunk_overlap=30, **settings_overrides)
    embeddings = HashingEmbeddings(256)
    models = FakeModelProvider(embeddings=embeddings)
    breakers = BreakerRegistry(failure_threshold=5, reset_timeout_s=30)
    profile = tech_profile() if with_profile else None
    blobs = InMemoryBlobStore()
    jobs = InMemoryJobRepository(uploads=blobs)
    vectors = InMemoryVectorRepository(jobs=jobs)
    ingestion = IngestionService(
        policy=default_engine(),
        settings=settings,
        vectors=vectors,
        jobs=jobs,
        blobs=blobs,
        models=models,
        breakers=breakers,
        profile=profile,
    )
    deps = RetrievalDeps(
        settings=settings, vectors=vectors, models=models, breakers=breakers, profile=profile
    )
    return Env(deps=deps, vectors=vectors, ingestion=ingestion, embeddings=embeddings)
