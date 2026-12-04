"""Checkpointer factory selection and the no-database failure paths."""

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from rag_harness_service.core.config import CheckpointerKind
from rag_harness_service.core.exceptions import ConfigurationError
from rag_harness_service.repositories.checkpoint import (
    InMemoryCheckpointerFactory,
    PostgresCheckpointerFactory,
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


def test_postgres_kind_selects_the_postgres_factory():
    settings = make_settings(
        checkpointer=CheckpointerKind.POSTGRES, database_url="postgresql://app@db:5432/rag"
    )

    assert isinstance(build_checkpointer_factory(settings), PostgresCheckpointerFactory)


def postgres_settings(**overrides):
    return make_settings(
        checkpointer=CheckpointerKind.POSTGRES,
        database_url="postgresql://app:pw@127.0.0.1:1/none_test",
        **overrides,
    )


def test_postgres_factory_requires_a_database_url():
    settings = make_settings(checkpointer=CheckpointerKind.MEMORY, database_url=None).model_copy(
        update={"checkpointer": CheckpointerKind.POSTGRES}
    )

    with pytest.raises(ConfigurationError, match="DATABASE_URL"):
        PostgresCheckpointerFactory(settings)


@pytest.mark.parametrize("schema", ["", "Lang", "a;b", "a b", "x" * 64, "1abc"])
def test_postgres_factory_rejects_unsafe_schema_names(schema: str):
    with pytest.raises(ConfigurationError, match="schema"):
        PostgresCheckpointerFactory(postgres_settings(), schema=schema)


async def test_unreachable_database_raises_a_typed_error_at_open_without_leaking_the_password():
    factory = PostgresCheckpointerFactory(postgres_settings(db_pool_timeout_seconds=0.5))

    with pytest.raises(ConfigurationError, match="could not connect") as raised:
        async with factory.open():
            pytest.fail("must not yield")

    assert "pw" not in raised.value.message.split("pool")[0]
    assert "127.0.0.1:1" not in raised.value.message
