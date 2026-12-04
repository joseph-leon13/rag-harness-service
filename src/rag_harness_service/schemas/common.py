"""Shared API schemas."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool


class ErrorBody(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    error: ErrorBody


class FlagUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: StrictBool


class FlagsResponse(BaseModel):
    flags: dict[str, bool]


class ReadyResponse(BaseModel):
    status: Literal["ready"] = "ready"


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    environment: str
    partition: str
