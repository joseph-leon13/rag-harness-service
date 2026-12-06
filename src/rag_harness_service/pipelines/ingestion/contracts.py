"""Chunking contracts shared by the chunkers and the indexing pipeline."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

from rag_harness_service.models.domain import ParentBlock


@dataclass(frozen=True, slots=True)
class ChunkDraft:
    text: str
    parent_id: str | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ChunkPlan:
    chunks: tuple[ChunkDraft, ...]
    parents: tuple[ParentBlock, ...]


class Chunker(Protocol):
    @property
    def version(self) -> str: ...

    def plan(self, text: str, *, media_type: str) -> ChunkPlan: ...
