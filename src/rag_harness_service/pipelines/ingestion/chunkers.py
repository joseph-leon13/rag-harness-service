"""The chunkers and the one place that picks one for a profile.

`RecursiveChunker` is today's splitter behind the `Chunker` protocol; with the default profile it
reproduces the pre-profile chunks byte for byte. `chunker_for` returns the table-aware chunker when
the profile asks for it, which falls back to the same recursive splitter for non-table text.
"""

from collections.abc import Callable

from rag_harness_service.core.config import Settings
from rag_harness_service.domain_profile.schema import LoadedProfile
from rag_harness_service.pipelines.ingestion.chunking import chunk_text
from rag_harness_service.pipelines.ingestion.contracts import ChunkDraft, Chunker, ChunkPlan
from rag_harness_service.pipelines.ingestion.table_chunker import TableAwareChunker

# Stamp-less chunking (no profile): never persisted, the legacy path records no chunker version.
LEGACY_CHUNKER_VERSION = "legacy"

Splitter = Callable[..., list[str]]


class RecursiveChunker:
    def __init__(
        self,
        *,
        chunk_size: int,
        chunk_overlap: int,
        version: str = LEGACY_CHUNKER_VERSION,
        split: Splitter = chunk_text,
    ) -> None:
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._version = version
        self._split = split

    @property
    def version(self) -> str:
        return self._version

    @property
    def chunk_size(self) -> int:
        return self._chunk_size

    @property
    def chunk_overlap(self) -> int:
        return self._chunk_overlap

    def split(
        self, text: str, *, chunk_size: int | None = None, chunk_overlap: int | None = None
    ) -> list[str]:
        """The raw splitter call (shared with the table chunker for non-table text and oversize
        rows)."""
        return self._split(
            text,
            chunk_size=self._chunk_size if chunk_size is None else chunk_size,
            chunk_overlap=self._chunk_overlap if chunk_overlap is None else chunk_overlap,
        )

    def plan(self, text: str, *, media_type: str) -> ChunkPlan:
        return ChunkPlan(chunks=tuple(ChunkDraft(piece) for piece in self.split(text)), parents=())


def chunker_for(
    profile: LoadedProfile | None, settings: Settings, *, split: Splitter = chunk_text
) -> Chunker:
    """No profile: the legacy recursive chunker at the settings' sizes, unstamped. A profile: its
    own sizes (None -> the settings'), stamped with `profile.chunker_version`."""
    if profile is None:
        return RecursiveChunker(
            chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap, split=split
        )
    spec = profile.profile.chunking
    recursive = RecursiveChunker(
        chunk_size=spec.chunk_size if spec.chunk_size is not None else settings.chunk_size,
        chunk_overlap=spec.chunk_overlap
        if spec.chunk_overlap is not None
        else settings.chunk_overlap,
        version=profile.chunker_version,
        split=split,
    )
    if spec.strategy == "table_aware":
        return TableAwareChunker(recursive, spec.table)
    return recursive
