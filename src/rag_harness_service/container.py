"""Dependency container: the one place concrete implementations are chosen.

STORAGE_BACKEND picks the in-memory reference repositories or the Postgres ones (one shared
PostgresDatabase pool). The lifespan owns every resource's lifetime, in an order that matters
(see `create_app`).
"""

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI

from rag_harness_service.api.errors import install_exception_handlers
from rag_harness_service.api.v1.router import api_router
from rag_harness_service.core.config import (
    CheckpointerKind,
    Environment,
    Settings,
    StorageBackend,
    get_settings,
)
from rag_harness_service.core.flags import (
    FeatureFlags,
    FlagStore,
    InMemoryFlagStore,
    default_flag_values,
)
from rag_harness_service.core.observability import configure_logging
from rag_harness_service.core.resilience import BreakerRegistry
from rag_harness_service.core.security.identity import IdentityProvider
from rag_harness_service.core.security.providers import build_identity_provider
from rag_harness_service.gateway.client import GatewayModelProvider
from rag_harness_service.gateway.types import ModelProvider
from rag_harness_service.gateway.validation import validate_model_aliases
from rag_harness_service.harness.context import HarnessDeps
from rag_harness_service.harness.graph import build_graph
from rag_harness_service.harness.memory.episodic import InMemoryEpisodicMemory
from rag_harness_service.harness.skills.loader import FileSkillLoader
from rag_harness_service.repositories.base import (
    CheckpointerFactory,
    EpisodicMemoryRepository,
    EvalDatasetRepository,
    FeedbackRepository,
    JobRepository,
    TraceRepository,
    VectorRepository,
)
from rag_harness_service.repositories.checkpoint import build_checkpointer_factory
from rag_harness_service.repositories.memory import (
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
from rag_harness_service.repositories.postgres.startup import (
    verify_database,
    verify_database_from_settings,
)
from rag_harness_service.repositories.postgres.vector import PostgresVectorRepository
from rag_harness_service.services.documents import DocumentService
from rag_harness_service.services.eval import EvalService
from rag_harness_service.services.feedback import CandidateReviewService, FeedbackService
from rag_harness_service.services.ingestion import IngestionService
from rag_harness_service.services.job_maintenance import JobMaintenance
from rag_harness_service.services.rag import RagService


@dataclass(frozen=True, slots=True)
class Container:
    settings: Settings
    identity_provider: IdentityProvider
    models: ModelProvider
    flags: FeatureFlags
    breakers: BreakerRegistry
    vectors: VectorRepository
    jobs: JobRepository
    traces: TraceRepository
    feedback: FeedbackRepository
    eval_dataset: EvalDatasetRepository
    episodic: EpisodicMemoryRepository
    checkpointer_factory: CheckpointerFactory
    deps: HarnessDeps
    ingestion: IngestionService
    feedback_service: FeedbackService
    documents: DocumentService
    review: CandidateReviewService
    job_maintenance: JobMaintenance
    database: PostgresDatabase | None  # None under the in-memory backend; the lifespan opens it


@dataclass(frozen=True, slots=True)
class _Repositories:
    vectors: VectorRepository
    jobs: JobRepository
    traces: TraceRepository
    feedback: FeedbackRepository
    eval_dataset: EvalDatasetRepository
    episodic: EpisodicMemoryRepository
    flag_store: FlagStore
    database: PostgresDatabase | None


def _build_repositories(settings: Settings) -> _Repositories:
    """The single place the storage backend is chosen."""
    if settings.storage_backend.value == StorageBackend.POSTGRES.value:
        database = PostgresDatabase.from_settings(settings)  # pool opens in the lifespan
        return _Repositories(
            vectors=PostgresVectorRepository(database),
            jobs=PostgresJobRepository(database),
            traces=PostgresTraceRepository(database),
            feedback=PostgresFeedbackRepository(database),
            eval_dataset=PostgresEvalDatasetRepository(database),
            episodic=PostgresEpisodicMemory(database),
            flag_store=PostgresFlagStore(database),
            database=database,
        )
    eval_dataset = InMemoryEvalDatasetRepository()
    return _Repositories(
        vectors=InMemoryVectorRepository(),
        jobs=InMemoryJobRepository(),
        traces=InMemoryTraceRepository(),
        feedback=InMemoryFeedbackRepository(eval_dataset),
        eval_dataset=eval_dataset,
        episodic=InMemoryEpisodicMemory(),
        flag_store=InMemoryFlagStore(),
        database=None,
    )


def build_container(
    settings: Settings,
    *,
    model_provider: ModelProvider | None = None,
    identity_provider: IdentityProvider | None = None,
) -> Container:
    """Wire everything that does not need an open pool or checkpointer. Tests inject the two
    providers. Nothing here touches the network: a bad alias or setting fails now, a bad database
    fails in the lifespan."""
    models = model_provider or GatewayModelProvider(settings)
    validate_model_aliases(settings, models)
    breakers = BreakerRegistry(
        failure_threshold=settings.breaker_failure_threshold,
        reset_timeout_s=settings.breaker_reset_seconds,
    )
    repos = _build_repositories(settings)
    vectors, jobs, traces = repos.vectors, repos.jobs, repos.traces
    eval_dataset, feedback = repos.eval_dataset, repos.feedback
    ingestion = IngestionService(
        settings=settings, vectors=vectors, jobs=jobs, models=models, breakers=breakers
    )
    return Container(
        settings=settings,
        identity_provider=identity_provider or build_identity_provider(settings),
        models=models,
        flags=FeatureFlags(repos.flag_store, default_flag_values(settings)),
        breakers=breakers,
        vectors=vectors,
        jobs=jobs,
        traces=traces,
        feedback=feedback,
        eval_dataset=eval_dataset,
        episodic=repos.episodic,
        checkpointer_factory=build_checkpointer_factory(settings),
        deps=HarnessDeps(
            settings=settings,
            vectors=vectors,
            models=models,
            breakers=breakers,
            skills=FileSkillLoader(),
        ),
        ingestion=ingestion,
        feedback_service=FeedbackService(traces, feedback),
        documents=DocumentService(settings=settings, vectors=vectors),
        review=CandidateReviewService(settings=settings, traces=traces, feedback=feedback),
        job_maintenance=JobMaintenance(
            jobs=jobs,
            active_jobs=ingestion.active_job_keys,
            lease_seconds=settings.ingest_job_lease_seconds,
            heartbeat_seconds=settings.ingest_heartbeat_seconds,
        ),
        database=repos.database,
    )


def create_app(
    settings: Settings | None = None,
    *,
    model_provider: ModelProvider | None = None,
    identity_provider: IdentityProvider | None = None,
) -> FastAPI:
    """Build the application. The container is built eagerly, so a bad configuration (for
    example a weak JWT secret outside development) fails here, not on the first request.

    The lifespan opens the database pool, verifies it, opens the checkpointer and builds
    everything that needs them. ASGI test clients do not run the lifespan on their own: tests
    enter `app.router.lifespan_context(app)`.
    """
    resolved = settings or get_settings()
    configure_logging(resolved.log_level)
    container = build_container(
        resolved, model_provider=model_provider, identity_provider=identity_provider
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # The exit stack unwinds LIFO, and the order is load-bearing. Shutdown runs:
        #   1. ingestion.aclose  (cancelled jobs are recorded as failed: the database must be open)
        #   2. job_maintenance.stop
        #   3. the checkpointer pool
        #   4. the application pool
        async with AsyncExitStack() as stack:
            if container.database is not None:
                await container.database.open()
                stack.push_async_callback(container.database.close)
                await verify_database(container.database)  # refuses unsafe roles / old schema
            elif container.settings.checkpointer.value == CheckpointerKind.POSTGRES.value:
                # Postgres used by the checkpointer alone: the same role and schema checks.
                await verify_database_from_settings(container.settings)
            checkpointer = await stack.enter_async_context(container.checkpointer_factory.open())
            graph = build_graph(container.deps, checkpointer)
            rag = RagService(
                graph=graph,
                deps=container.deps,
                traces=container.traces,
                episodic=container.episodic,
                flags=container.flags,
            )
            app.state.rag = rag
            app.state.eval_service = EvalService(
                rag, container.models, container.flags, container.settings
            )
            await container.job_maintenance.start()
            stack.push_async_callback(container.job_maintenance.stop)
            stack.push_async_callback(container.ingestion.aclose)
            yield

    # Interactive docs and the schema are unauthenticated: serve them in development only.
    # app.openapi() stays callable in every environment (tests enumerate routes with it).
    docs_enabled = resolved.environment is Environment.DEVELOPMENT
    app = FastAPI(
        title="rag-harness-service",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs" if docs_enabled else None,
        redoc_url="/redoc" if docs_enabled else None,
        openapi_url="/openapi.json" if docs_enabled else None,
    )
    app.state.container = container
    install_exception_handlers(app)
    app.include_router(api_router)
    return app
