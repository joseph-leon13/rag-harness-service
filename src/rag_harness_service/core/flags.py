"""Feature flags: allowlisted names, pluggable store, admin-only toggling."""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from enum import StrEnum

from rag_harness_service.core.config import Settings
from rag_harness_service.core.exceptions import AuthorizationError, UnknownFlagError
from rag_harness_service.core.security.identity import Identity
from rag_harness_service.core.text import NulRejectingRepository


class FlagName(StrEnum):
    """The allowlist. A name not listed here cannot be read or toggled."""

    HITL_LOW_CONFIDENCE = "hitl_low_confidence"
    HISTORY_COMPACTION = "history_compaction"
    LLM_JUDGE = "llm_judge"
    # Retrieval killswitches: a flag can only turn a stage OFF (it ANDs with the setting).
    RETRIEVAL_LEXICAL = "retrieval_lexical"
    RETRIEVAL_IDENTIFIER = "retrieval_identifier"
    RETRIEVAL_DIVERSITY = "retrieval_diversity"  # near-duplicate drop / per-document cap / MMR


class FlagStore(NulRejectingRepository, ABC):
    @abstractmethod
    async def get(self, name: FlagName) -> bool | None: ...  # None = unset -> default

    @abstractmethod
    async def set(
        self, name: FlagName, enabled: bool, *, updated_by: str | None = None
    ) -> None: ...

    @abstractmethod
    async def all(self) -> dict[FlagName, bool]: ...


class InMemoryFlagStore(FlagStore):
    def __init__(self) -> None:
        self._values: dict[FlagName, bool] = {}

    async def get(self, name: FlagName) -> bool | None:
        return self._values.get(name)

    async def set(self, name: FlagName, enabled: bool, *, updated_by: str | None = None) -> None:
        self._values[name] = enabled

    async def all(self) -> dict[FlagName, bool]:
        return dict(self._values)


def parse_flag_name(raw: str) -> FlagName:
    try:
        return FlagName(raw)
    except ValueError:
        raise UnknownFlagError(f"unknown flag: {raw!r}", details={"flag": raw}) from None


def default_flag_values(settings: Settings) -> dict[FlagName, bool]:
    return {name: True for name in FlagName}


class FeatureFlags:
    def __init__(self, store: FlagStore, defaults: Mapping[FlagName, bool]) -> None:
        self._store = store
        self._defaults = dict(defaults)

    async def is_enabled(self, name: FlagName) -> bool:
        stored = await self._store.get(name)
        if stored is not None:
            return stored
        return self._defaults.get(name, False)

    async def values(self, names: Iterable[FlagName]) -> dict[FlagName, bool]:
        """ONE store read (`all()`) for several flags; unset names take their default."""
        stored = await self._store.all()
        return {
            name: stored[name] if name in stored else self._defaults.get(name, False)
            for name in names
        }

    async def snapshot(self) -> dict[str, bool]:
        return {name.value: await self.is_enabled(name) for name in FlagName}

    async def set_flag(
        self, actor: Identity, name: str, enabled: bool, *, admin_role: str
    ) -> dict[str, bool]:
        # Authorise before name lookup so non-admins cannot probe the allowlist.
        if not actor.has_role(admin_role):
            raise AuthorizationError("admin role required to change flags")
        await self._store.set(
            parse_flag_name(name), enabled, updated_by=f"{actor.tenant_id}:{actor.user_id}"
        )
        return await self.snapshot()
