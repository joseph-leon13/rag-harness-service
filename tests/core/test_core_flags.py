import pytest

from rag_harness_service.core.exceptions import AuthorizationError, UnknownFlagError
from rag_harness_service.core.flags import (
    FeatureFlags,
    FlagName,
    InMemoryFlagStore,
    default_flag_values,
    parse_flag_name,
)
from rag_harness_service.core.security.identity import Classification, Identity
from tests.fakes import make_settings


def actor(*roles: str) -> Identity:
    return Identity("t", "u", Classification.INTERNAL, frozenset(roles))


@pytest.fixture
def flags():
    return FeatureFlags(InMemoryFlagStore(), default_flag_values(make_settings()))


def test_defaults_all_true():
    assert default_flag_values(make_settings()) == {n: True for n in FlagName}


async def test_snapshot_uses_defaults(flags):
    assert await flags.snapshot() == {n.value: True for n in FlagName}


async def test_store_overrides_default(flags):
    await flags.set_flag(actor("admin"), "llm_judge", False, admin_role="admin")
    assert await flags.is_enabled(FlagName.LLM_JUDGE) is False
    assert (await flags.snapshot())["llm_judge"] is False
    assert await flags.is_enabled(FlagName.HITL_LOW_CONFIDENCE) is True


async def test_non_admin_raises_and_changes_nothing(flags):
    with pytest.raises(AuthorizationError):
        await flags.set_flag(actor("user"), "llm_judge", False, admin_role="admin")
    assert await flags.is_enabled(FlagName.LLM_JUDGE) is True


async def test_unknown_flag_raises(flags):
    with pytest.raises(UnknownFlagError):
        await flags.set_flag(actor("admin"), "nope", True, admin_role="admin")


async def test_non_admin_unknown_flag_gets_authorization_error(flags):
    with pytest.raises(AuthorizationError):
        await flags.set_flag(actor(), "nope", True, admin_role="admin")


def test_parse_flag_name():
    assert parse_flag_name("llm_judge") is FlagName.LLM_JUDGE
    with pytest.raises(UnknownFlagError):
        parse_flag_name("LLM_JUDGE ")


async def test_no_default_means_disabled():
    f = FeatureFlags(InMemoryFlagStore(), {})
    assert await f.is_enabled(FlagName.LLM_JUDGE) is False


async def test_store_all_returns_copy():
    store = InMemoryFlagStore()
    await store.set(FlagName.LLM_JUDGE, True)
    snapshot = await store.all()
    snapshot[FlagName.HISTORY_COMPACTION] = True
    assert await store.get(FlagName.HISTORY_COMPACTION) is None


class RecordingStore(InMemoryFlagStore):
    def __init__(self) -> None:
        super().__init__()
        self.updated_by: list[str | None] = []

    async def set(self, name, enabled, *, updated_by=None):
        self.updated_by.append(updated_by)
        await super().set(name, enabled, updated_by=updated_by)


async def test_set_flag_records_who_changed_it_as_tenant_and_user():
    store = RecordingStore()
    flags = FeatureFlags(store, default_flag_values(make_settings()))

    await flags.set_flag(
        Identity("acme", "root", Classification.INTERNAL, frozenset({"admin"})),
        "llm_judge",
        False,
        admin_role="admin",
    )

    assert store.updated_by == ["acme:root"]


async def test_updated_by_is_optional_on_the_store():
    store = InMemoryFlagStore()
    await store.set(FlagName.LLM_JUDGE, False)
    await store.set(FlagName.LLM_JUDGE, True, updated_by="t:u")

    assert await store.get(FlagName.LLM_JUDGE) is True
