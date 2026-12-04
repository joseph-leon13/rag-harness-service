"""In-memory episodic memory. Recorded on answered turns; NOT injected into prompts yet (gap)."""

import asyncio
from collections import OrderedDict

from rag_harness_service.models.domain import Episode
from rag_harness_service.repositories.base import EpisodicMemoryRepository

MAX_EPISODES_PER_USER = 200


class InMemoryEpisodicMemory(EpisodicMemoryRepository):
    """Scoped by (tenant_id, user_id). `record` is idempotent on (tenant_id, trace_id) so a
    replayed turn does not duplicate its episode."""

    def __init__(self, *, max_per_user: int = MAX_EPISODES_PER_USER) -> None:
        self._max_per_user = max_per_user
        self._episodes: dict[tuple[str, str], OrderedDict[str, Episode]] = {}
        self._lock = asyncio.Lock()

    async def record(self, episode: Episode) -> None:
        async with self._lock:
            bucket = self._episodes.setdefault((episode.tenant_id, episode.user_id), OrderedDict())
            if episode.trace_id in bucket:
                return
            bucket[episode.trace_id] = episode
            while len(bucket) > self._max_per_user:
                bucket.popitem(last=False)

    async def recent(self, tenant_id: str, user_id: str, *, limit: int = 5) -> list[Episode]:
        if limit < 1:
            return []
        async with self._lock:
            bucket = self._episodes.get((tenant_id, user_id))
            return list(reversed(list(bucket.values())))[:limit] if bucket else []
