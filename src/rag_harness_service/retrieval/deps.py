"""What the retrieval pipeline reads from the application: kept apart from the harness so the
pipeline never imports it."""

from dataclasses import dataclass

from rag_harness_service.core.config import Settings
from rag_harness_service.core.resilience import BreakerRegistry
from rag_harness_service.domain_profile.schema import LoadedProfile
from rag_harness_service.gateway.types import ModelProvider
from rag_harness_service.repositories.base import VectorRepository


@dataclass(frozen=True, slots=True)
class RetrievalDeps:
    settings: Settings
    vectors: VectorRepository
    models: ModelProvider
    breakers: BreakerRegistry
    profile: LoadedProfile | None = None
