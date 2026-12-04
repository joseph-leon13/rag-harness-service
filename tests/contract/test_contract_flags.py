"""Contract tests (memory AND Postgres) for the flag store, plus Postgres-only durability."""

import logging

import pytest

from rag_harness_service.core.flags import FeatureFlags, FlagName
from rag_harness_service.repositories.postgres.flags import PostgresFlagStore


async def test_an_unset_flag_is_none_and_all_is_empty(repos) -> None:
    assert await repos.flags.get(FlagName.LLM_JUDGE) is None
    assert await repos.flags.all() == {}


async def test_set_then_get_and_overwrite(repos) -> None:
    await repos.flags.set(FlagName.LLM_JUDGE, False)
    assert await repos.flags.get(FlagName.LLM_JUDGE) is False
    await repos.flags.set(FlagName.LLM_JUDGE, True, updated_by="tenant-a:admin")
    assert await repos.flags.get(FlagName.LLM_JUDGE) is True
    assert await repos.flags.get(FlagName.HISTORY_COMPACTION) is None


async def test_all_returns_every_stored_flag(repos) -> None:
    await repos.flags.set(FlagName.LLM_JUDGE, False)
    await repos.flags.set(FlagName.HITL_LOW_CONFIDENCE, True)
    assert await repos.flags.all() == {
        FlagName.LLM_JUDGE: False,
        FlagName.HITL_LOW_CONFIDENCE: True,
    }


async def test_feature_flags_fall_back_to_defaults_when_unset(repos) -> None:
    flags = FeatureFlags(repos.flags, {name: True for name in FlagName})
    assert await flags.is_enabled(FlagName.LLM_JUDGE) is True
    await repos.flags.set(FlagName.LLM_JUDGE, False)
    assert await flags.is_enabled(FlagName.LLM_JUDGE) is False


# ---------------------------------------------------------------- Postgres only


async def test_flags_survive_a_new_store_instance_and_record_updated_by(repos) -> None:
    if repos.backend == "memory":
        pytest.skip("postgres-only: durability")
    await repos.flags.set(FlagName.LLM_JUDGE, False, updated_by="tenant-a:admin-1")
    fresh = PostgresFlagStore(repos.db)
    assert await fresh.get(FlagName.LLM_JUDGE) is False
    async with repos.db.global_tx() as cur:
        await cur.execute("SELECT updated_by FROM rag.feature_flags WHERE name = 'llm_judge'")
        assert (await cur.fetchone())["updated_by"] == "tenant-a:admin-1"
    await repos.flags.set(FlagName.LLM_JUDGE, True, updated_by="tenant-b:admin-2")
    async with repos.db.global_tx() as cur:
        await cur.execute("SELECT enabled, updated_by FROM rag.feature_flags")
        assert await cur.fetchall() == [{"enabled": True, "updated_by": "tenant-b:admin-2"}]


async def test_all_skips_names_no_longer_in_the_allowlist_with_a_warning(repos, caplog) -> None:
    if repos.backend == "memory":
        pytest.skip("postgres-only: stored names")
    await repos.flags.set(FlagName.LLM_JUDGE, True)
    async with repos.db.global_tx() as cur:
        await cur.execute("INSERT INTO rag.feature_flags (name, enabled) VALUES ('retired', true)")
    with caplog.at_level(logging.WARNING):
        assert await repos.flags.all() == {FlagName.LLM_JUDGE: True}
    assert any("retired" in record.getMessage() for record in caplog.records)
