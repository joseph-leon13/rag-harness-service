"""Clearance-gated tool registry. Not yet wired into the graph (Phase 1 known gap)."""

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from rag_harness_service.core.exceptions import (
    AuthorizationError,
    ConfigurationError,
    NotFoundError,
)
from rag_harness_service.core.security.identity import Classification, Identity


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    required_clearance: Classification
    handler: Callable[..., Any]  # sync or async


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ConfigurationError(f"tool already registered: {spec.name}")
        self._tools[spec.name] = spec

    def available_for(self, identity: Identity) -> list[ToolSpec]:
        return sorted(
            (t for t in self._tools.values() if identity.can_access(t.required_clearance)),
            key=lambda t: t.name,
        )

    async def invoke(self, identity: Identity, name: str, **kwargs: Any) -> Any:
        spec = self._tools.get(name)
        if spec is None:
            raise NotFoundError(f"unknown tool: {name}", details={"tool": name})
        if not identity.can_access(spec.required_clearance):
            raise AuthorizationError(f"clearance too low for tool: {name}")
        result = spec.handler(**kwargs)
        if inspect.isawaitable(result):
            result = await result
        return result
