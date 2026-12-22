"""The single place the storage backend is chosen. FastAPI-free, so the eval CLI can build the
same repositories without importing the API container."""

from dataclasses import dataclass

from rag_harness_service.core.config import Settings, StorageBackend
from rag_harness_service.core.flags import FlagStore, InMemoryFlagStore
from rag_harness_service.harness.memory.episodic import InMemoryEpisodicMemory
from rag_harness_service.repositories.base import (
    BlobStore,
    EpisodicMemoryRepository,
    EvalDatasetRepository,
    FeedbackRepository,
    JobRepository,
    TraceRepository,
    VectorRepository,
)
from rag_harness_service.repositories.memory import (
    InMemoryBlobStore,
    InMemoryEvalDatasetRepository,
    InMemoryFeedbackRepository,
    InMemoryJobRepository,
    InMemoryTraceRepository,
    InMemoryVectorRepository,
)
from rag_harness_service.repositories.postgres.database import PostgresDatabase
from rag_harness_service.repositories.postgres.flags import PostgresFlagStore
from rag_harness_service.repositories.postgres.jobs import PostgresJobRepository
from rag_harness_service.repositories.postgres.records import (
    PostgresEpisodicMemory,
    PostgresEvalDatasetRepository,
    PostgresFeedbackRepository,
    PostgresTraceRepository,
)
from rag_harness_service.repositories.postgres.uploads import PostgresBlobStore
from rag_harness_service.repositories.postgres.vector import PostgresVectorRepository


@dataclass(frozen=True, slots=True)
class Repositories:
    vectors: VectorRepository
    jobs: JobRepository
    traces: TraceRepository
    feedback: FeedbackRepository
    eval_dataset: EvalDatasetRepository
    episodic: EpisodicMemoryRepository
    flag_store: FlagStore
    blobs: BlobStore
    database: PostgresDatabase | None


def build_repositories(settings: Settings) -> Repositories:
    """The single place the storage backend is chosen."""
    if settings.storage_backend.value == StorageBackend.POSTGRES.value:
        database = PostgresDatabase.from_settings(settings)  # pool opens in the lifespan
        return Repositories(
            vectors=PostgresVectorRepository(database),
            jobs=PostgresJobRepository(database),
            traces=PostgresTraceRepository(database),
            feedback=PostgresFeedbackRepository(database),
            eval_dataset=PostgresEvalDatasetRepository(database),
            episodic=PostgresEpisodicMemory(database),
            flag_store=PostgresFlagStore(database),
            blobs=PostgresBlobStore(database),
            database=database,
        )
    eval_dataset = InMemoryEvalDatasetRepository()
    blobs = InMemoryBlobStore()
    jobs = InMemoryJobRepository(uploads=blobs)
    return Repositories(
        vectors=InMemoryVectorRepository(jobs=jobs),
        jobs=jobs,
        traces=InMemoryTraceRepository(),
        feedback=InMemoryFeedbackRepository(eval_dataset),
        eval_dataset=eval_dataset,
        episodic=InMemoryEpisodicMemory(),
        flag_store=InMemoryFlagStore(),
        blobs=blobs,
        database=None,
    )
