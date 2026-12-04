"""Checkpointer factories. Phase 1 is memory only; Postgres arrives in phase 2."""

from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from rag_harness_service.core.config import CheckpointerKind, Settings
from rag_harness_service.core.exceptions import ConfigurationError
from rag_harness_service.repositories.base import CheckpointerFactory


class InMemoryCheckpointerFactory(CheckpointerFactory):
    def open(self) -> AbstractAsyncContextManager[BaseCheckpointSaver]:
        return self._open()

    @asynccontextmanager
    async def _open(self) -> AsyncIterator[BaseCheckpointSaver]:
        yield InMemorySaver()


def build_checkpointer_factory(settings: Settings) -> CheckpointerFactory:
    if settings.checkpointer is CheckpointerKind.MEMORY:
        return InMemoryCheckpointerFactory()
    raise ConfigurationError(
        f"checkpointer '{settings.checkpointer.value}' is not available (phase 2)"
    )
