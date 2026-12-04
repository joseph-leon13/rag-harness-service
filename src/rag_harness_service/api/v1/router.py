"""The /api/v1 router. Health is the only unauthenticated route; every other router carries
the bearer dependency at router level (a gate test enforces it)."""

from typing import Annotated

from fastapi import APIRouter, Depends

from rag_harness_service.api.deps import get_settings_dep
from rag_harness_service.api.v1 import evals, feedback, flags, rag
from rag_harness_service.core.config import Settings
from rag_harness_service.schemas.common import HealthResponse

api_router = APIRouter(prefix="/api/v1")


@api_router.get("/health", tags=["health"])
async def health(settings: Annotated[Settings, Depends(get_settings_dep)]) -> HealthResponse:
    return HealthResponse(
        environment=settings.environment.value, partition=settings.aws_partition.value
    )


api_router.include_router(rag.router)
api_router.include_router(feedback.router)
api_router.include_router(evals.router)
api_router.include_router(flags.router)
