"""Checkpointer factory selection."""

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from rag_harness_service.core.config import CheckpointerKind
from rag_harness_service.core.exceptions import ConfigurationError
from rag_harness_service.repositories.checkpoint import (
    InMemoryCheckpointerFactory,
    build_checkpointer_factory,
)
from tests.fakes import make_settings


async def test_memory_factory_yields_fresh_saver_per_open():
    factory = build_checkpointer_factory(make_settings())

    assert isinstance(factory, InMemoryCheckpointerFactory)
    async with factory.open() as first:
        assert isinstance(first, InMemorySaver)
    async with factory.open() as second:
        assert second is not first


def test_postgres_is_refused_in_phase_one():
    settings = make_settings(checkpointer=CheckpointerKind.POSTGRES)

    with pytest.raises(ConfigurationError, match="phase 2"):
        build_checkpointer_factory(settings)
