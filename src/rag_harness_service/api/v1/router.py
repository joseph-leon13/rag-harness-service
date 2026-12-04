"""The /api/v1 router. Health and readiness are the only unauthenticated routes; every other
router carries the bearer dependency at router level (a gate test enforces it)."""

from typing import Annotated

from fastapi import APIRouter, Depends

from rag_harness_service.api.deps import get_checkpointer_factory, get_database, get_settings_dep
from rag_harness_service.api.v1 import documents, evals, feedback, flags, rag
from rag_harness_service.core.config import Settings
from rag_harness_service.core.exceptions import ServiceUnavailableError
from rag_harness_service.repositories.base import CheckpointerFactory
from rag_harness_service.repositories.postgres.database import PostgresDatabase
from rag_harness_service.schemas.common import HealthResponse, ReadyResponse

READY_PING_TIMEOUT_SECONDS = 2.0

api_router = APIRouter(prefix="/api/v1")


@api_router.get("/health", tags=["health"])
async def health(settings: Annotated[Settings, Depends(get_settings_dep)]) -> HealthResponse:
    """Liveness: never touches the database (it is the image HEALTHCHECK)."""
    return HealthResponse(
        environment=settings.environment.value, partition=settings.aws_partition.value
    )


@api_router.get("/ready", tags=["health"])
async def ready(
    database: Annotated[PostgresDatabase | None, Depends(get_database)],
    checkpointer: Annotated[CheckpointerFactory, Depends(get_checkpointer_factory)],
) -> ReadyResponse:
    """Readiness: EVERY Postgres pool in use (the application pool and the checkpointer's own
    pool) answers a trivial query. A failure is a bare 503 with no detail (no host, port, role or
    driver text reaches an unauthenticated caller)."""
    app_ready = database is None or await database.ping(timeout_s=READY_PING_TIMEOUT_SECONDS)
    checkpointer_ready = await checkpointer.ping(timeout_s=READY_PING_TIMEOUT_SECONDS)
    if not (app_ready and checkpointer_ready):
        raise ServiceUnavailableError("service is not ready")
    return ReadyResponse()


api_router.include_router(rag.router)
api_router.include_router(documents.router)
api_router.include_router(feedback.router)
api_router.include_router(evals.router)
api_router.include_router(flags.router)
