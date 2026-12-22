"""Dependency container: the one place concrete implementations are chosen.

STORAGE_BACKEND picks the in-memory reference repositories or the Postgres ones (one shared
PostgresDatabase pool). The lifespan owns every resource's lifetime, in an order that matters
(see `create_app`).
"""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI
from opentelemetry.instrumentation.psycopg import PsycopgInstrumentor

from rag_harness_service.api.errors import install_exception_handlers
from rag_harness_service.api.v1.router import api_router
from rag_harness_service.authz.engine import PolicyEngine
from rag_harness_service.authz.loader import load_policy
from rag_harness_service.core.config import (
    CheckpointerKind,
    Environment,
    Settings,
    get_settings,
)
from rag_harness_service.core.exceptions import ConfigurationError
from rag_harness_service.core.flags import FeatureFlags, default_flag_values
from rag_harness_service.core.observability import configure_logging
from rag_harness_service.core.resilience import BreakerRegistry
from rag_harness_service.core.security.identity import IdentityProvider
from rag_harness_service.core.security.providers import build_identity_provider
from rag_harness_service.core.telemetry import (
    Telemetry,
    activate,
    build_telemetry,
    deactivate,
)
from rag_harness_service.core.tracing_guard import enforce_tracing_off
from rag_harness_service.domain_profile.loader import load_profile
from rag_harness_service.domain_profile.schema import LoadedProfile
from rag_harness_service.gateway.client import GatewayModelProvider
from rag_harness_service.gateway.types import ModelProvider
from rag_harness_service.harness.context import HarnessDeps
from rag_harness_service.harness.graph import build_graph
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
from rag_harness_service.repositories.factory import build_repositories
from rag_harness_service.repositories.postgres.database import PostgresDatabase
from rag_harness_service.repositories.postgres.startup import (
    verify_database,
    verify_database_from_settings,
)
from rag_harness_service.services.documents import DocumentService
from rag_harness_service.services.eval import EvalService
from rag_harness_service.services.feedback import CandidateReviewService, FeedbackService
from rag_harness_service.services.ingestion import IngestionService
from rag_harness_service.services.job_maintenance import JobMaintenance
from rag_harness_service.services.provenance import SourceAuthority
from rag_harness_service.services.rag import RagService

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Container:
    settings: Settings
    identity_provider: IdentityProvider
    models: ModelProvider
    flags: FeatureFlags
    policy: PolicyEngine  # the one authorization policy: visibility scopes and action checks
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
    telemetry: Telemetry


def check_retrieval_profile(settings: Settings, profile: LoadedProfile) -> None:
    """Refuse to start with a retrieval leg switched on that the profile cannot serve."""
    if settings.retrieval_identifier_enabled and not profile.profile.identifiers:
        raise ConfigurationError(
            f"RETRIEVAL_IDENTIFIER_ENABLED needs a domain profile with identifier specs; "
            f"{profile.source!r} has none"
        )


def build_container(
    settings: Settings,
    *,
    model_provider: ModelProvider | None = None,
    identity_provider: IdentityProvider | None = None,
    telemetry: Telemetry | None = None,
) -> Container:
    """Wire everything that does not need an open pool or checkpointer. Tests inject the two
    providers and, for exporter-level tests, the telemetry. Nothing here touches the network: a
    bad setting fails now; a bad database or Gateway fails in the lifespan."""
    enforce_tracing_off()  # every app, any provider: a tracer would ship prompts out
    telemetry = telemetry or build_telemetry(
        service_name=settings.telemetry_service_name,
        otlp_endpoint=settings.telemetry_otlp_endpoint,
    )
    activate(telemetry)  # the span and metric helpers use this container's providers
    # The real provider needs GATEWAY_BASE_URL and GATEWAY_API_KEY and raises ConfigurationError
    # without them, in every environment. It does no I/O here; `verify` runs in the lifespan.
    models = model_provider or GatewayModelProvider(settings)
    if telemetry.instrument_libraries and isinstance(models, GatewayModelProvider):
        models.instrument_http(telemetry)
    breakers = BreakerRegistry(
        failure_threshold=settings.breaker_failure_threshold,
        reset_timeout_s=settings.breaker_reset_seconds,
    )
    # Fails closed: an unreadable or inconsistent profile stops startup, never a query.
    profile = load_profile(
        settings.domain_profile,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    check_retrieval_profile(settings, profile)
    # Fails closed like the profile: an invalid policy stops startup.
    policy = PolicyEngine(load_policy(settings.authz_policy, admin_role=settings.admin_role))
    repos = build_repositories(settings)
    vectors, jobs, traces = repos.vectors, repos.jobs, repos.traces
    eval_dataset, feedback = repos.eval_dataset, repos.feedback
    ingestion = IngestionService(
        settings=settings,
        vectors=vectors,
        jobs=jobs,
        blobs=repos.blobs,
        models=models,
        breakers=breakers,
        policy=policy,
        profile=profile,
    )
    return Container(
        settings=settings,
        identity_provider=identity_provider or build_identity_provider(settings),
        models=models,
        flags=FeatureFlags(repos.flag_store, default_flag_values(settings)),
        policy=policy,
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
            policy=policy,
            profile=profile,
        ),
        ingestion=ingestion,
        feedback_service=FeedbackService(traces, feedback),
        documents=DocumentService(vectors=vectors, policy=policy),
        review=CandidateReviewService(
            policy=policy,
            authority=SourceAuthority(vectors, policy),
            traces=traces,
            feedback=feedback,
        ),
        job_maintenance=JobMaintenance(
            jobs=jobs,
            active_jobs=ingestion.active_job_keys,
            resume=ingestion.resume,
            lease_seconds=settings.ingest_job_lease_seconds,
            heartbeat_seconds=settings.ingest_heartbeat_seconds,
            max_recoveries=settings.ingest_max_recoveries,
            recovery_batch=settings.ingest_recovery_batch,
        ),
        database=repos.database,
        telemetry=telemetry,
    )


HEALTH_PATHS = frozenset({"/api/v1/health", "/api/v1/ready"})


def _is_health_check(scope: Any) -> bool:
    return scope.get("path") in HEALTH_PATHS


def create_app(
    settings: Settings | None = None,
    *,
    model_provider: ModelProvider | None = None,
    identity_provider: IdentityProvider | None = None,
    telemetry: Telemetry | None = None,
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
        resolved,
        model_provider=model_provider,
        identity_provider=identity_provider,
        telemetry=telemetry,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # The exit stack unwinds LIFO, and the order is load-bearing. Shutdown runs:
        #   1. ingestion.aclose  (cancelled jobs are left queued/running for the next start to
        #      resume, NOT failed: the database must be open; they may still be mid-call to the
        #      Gateway, so the model clients outlive them)
        #   2. job_maintenance.stop
        #   3. the checkpointer pool
        #   4. the application pool
        #   5. models.aclose (the Gateway clients: nothing uses a model any more)
        #   6. the psycopg instrumentation, then the telemetry flush (last: it records the rest)
        async with AsyncExitStack() as stack:
            # Flushing may wait on a slow collector: off the event loop.
            stack.push_async_callback(asyncio.to_thread, container.telemetry.shutdown)
            stack.callback(deactivate, container.telemetry)
            if container.telemetry.instrument_libraries:
                # Before any pool opens: it wraps psycopg's connect. SQL text is recorded with its
                # placeholders; bound parameters never are (capture_parameters stays off).
                instrumentor = PsycopgInstrumentor()
                instrumentor.instrument(
                    tracer_provider=container.telemetry.tracer_provider,
                    capture_parameters=False,
                    enable_commenter=False,
                    skip_dep_check=True,
                )
                stack.callback(instrumentor.uninstrument)
            stack.push_async_callback(container.models.aclose)
            if container.database is not None:
                await container.database.open()
                stack.push_async_callback(container.database.close)
                await verify_database(container.database)  # refuses unsafe roles / old schema
            elif container.settings.checkpointer.value == CheckpointerKind.POSTGRES.value:
                # Postgres used by the checkpointer alone: the same role and schema checks.
                await verify_database_from_settings(container.settings)
            # After the database check: a Gateway without its database, or without the configured
            # aliases, refuses to start (the process exits and the orchestrator restarts it).
            report = await container.models.verify(container.settings.required_aliases)
            logger.info(
                "gateway verified: litellm_version=%s aliases=%d",
                report.version,
                len(report.aliases),
            )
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
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs" if docs_enabled else None,
        redoc_url="/redoc" if docs_enabled else None,
        openapi_url="/openapi.json" if docs_enabled else None,
        # FastAPI's own OpenTelemetry support: one server span and the request-duration metric per
        # request, on this container's providers. No log records (they would carry exception text),
        # no per-operation spans, no environment auto-configuration, health checks excluded.
        telemetry={
            "tracer_provider": container.telemetry.tracer_provider,
            "meter_provider": container.telemetry.meter_provider,
            "tracing": True,
            "metrics": True,
            "logs": False,
            "operation_spans": False,
            "auto_configure": False,
            "exclude": _is_health_check,
        },
    )
    app.state.container = container
    install_exception_handlers(app)
    app.include_router(api_router)
    return app
