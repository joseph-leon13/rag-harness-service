"""Dependency container: the one place concrete implementations are chosen.

Phase 2 swaps the in-memory repositories here (and nowhere else) for Postgres ones.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI

from rag_harness_service.api.errors import install_exception_handlers
from rag_harness_service.api.v1.router import api_router
from rag_harness_service.core.config import Environment, Settings, get_settings
from rag_harness_service.core.flags import (
    FeatureFlags,
    InMemoryFlagStore,
    default_flag_values,
)
from rag_harness_service.core.observability import configure_logging
from rag_harness_service.core.resilience import BreakerRegistry
from rag_harness_service.core.security.identity import IdentityProvider
from rag_harness_service.core.security.providers import build_identity_provider
from rag_harness_service.gateway.client import GatewayModelProvider
from rag_harness_service.gateway.types import ModelProvider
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
from rag_harness_service.services.eval import EvalService
from rag_harness_service.services.feedback import FeedbackService
from rag_harness_service.services.ingestion import IngestionService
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


def build_container(
    settings: Settings,
    *,
    model_provider: ModelProvider | None = None,
    identity_provider: IdentityProvider | None = None,
) -> Container:
    """Wire everything that does not need an open checkpointer. Tests inject the two providers."""
    models = model_provider or GatewayModelProvider(settings)
    breakers = BreakerRegistry(
        failure_threshold=settings.breaker_failure_threshold,
        reset_timeout_s=settings.breaker_reset_seconds,
    )
    vectors = InMemoryVectorRepository()
    jobs = InMemoryJobRepository()
    traces = InMemoryTraceRepository()
    feedback = InMemoryFeedbackRepository()
    return Container(
        settings=settings,
        identity_provider=identity_provider or build_identity_provider(settings),
        models=models,
        flags=FeatureFlags(InMemoryFlagStore(), default_flag_values(settings)),
        breakers=breakers,
        vectors=vectors,
        jobs=jobs,
        traces=traces,
        feedback=feedback,
        eval_dataset=InMemoryEvalDatasetRepository(),
        episodic=InMemoryEpisodicMemory(),
        checkpointer_factory=build_checkpointer_factory(settings),
        deps=HarnessDeps(
            settings=settings,
            vectors=vectors,
            models=models,
            breakers=breakers,
            skills=FileSkillLoader(),
        ),
        ingestion=IngestionService(
            settings=settings, vectors=vectors, jobs=jobs, models=models, breakers=breakers
        ),
        feedback_service=FeedbackService(traces, feedback),
    )


def create_app(
    settings: Settings | None = None,
    *,
    model_provider: ModelProvider | None = None,
    identity_provider: IdentityProvider | None = None,
) -> FastAPI:
    """Build the application. The container is built eagerly, so a bad configuration (for
    example a weak JWT secret outside development) fails here, not on the first request.

    The lifespan opens the checkpointer and builds everything that needs it. ASGI test clients
    do not run the lifespan on their own: tests enter `app.router.lifespan_context(app)`.
    """
    resolved = settings or get_settings()
    configure_logging(resolved.log_level)
    container = build_container(
        resolved, model_provider=model_provider, identity_provider=identity_provider
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with container.checkpointer_factory.open() as checkpointer:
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
            try:
                yield
            finally:
                await container.ingestion.aclose()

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
