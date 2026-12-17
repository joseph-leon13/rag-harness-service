"""Document management schemas. Owner ids are never returned: only whether the caller owns it."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict

from rag_harness_service.core.security.identity import Classification


class DocumentResponse(BaseModel):
    doc_id: str
    source_name: str
    classification: Classification
    department: str | None
    region: str | None
    tags: list[str]
    chunk_count: int
    embedding_model: str
    created_at: datetime
    updated_at: datetime
    owned_by_caller: bool


class ReclassifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    classification: Classification
