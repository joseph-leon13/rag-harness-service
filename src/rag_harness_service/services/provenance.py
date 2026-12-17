"""Stale authority: stored state is served only if every source document is readable NOW.

Stored conversation state (checkpoints, traces, feedback) never carries authority. Authority is
always the caller's current verified token, and a stored derivative is served only when every
document it was built from passes the caller's current visibility scope.

- `SourceAuthority.unreadable` answers "which of these documents may this caller no longer read?".
  A deleted document and a hidden one are indistinguishable (both are simply not visible).
- `ContinuationGrant` is the proof that a thread was checked for one caller. It can be built only by
  `SourceAuthority.authorize_continuation`; the graph runners in `RagService` require one, so no
  path reaches the graph without the check (gate: tests/authz/test_authz_provenance_gate.py).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from rag_harness_service.authz.engine import PolicyEngine
from rag_harness_service.core.exceptions import ThreadStaleError
from rag_harness_service.core.security.identity import Identity
from rag_harness_service.repositories.base import VectorRepository

THREAD_STALE_MESSAGE = (
    "this thread was built from documents you can no longer read; start a new thread"
)


@dataclass(frozen=True, slots=True)
class ContinuationGrant:
    """A thread checked against the current authority of one caller. Never construct directly:
    only `SourceAuthority.authorize_continuation` mints it."""

    tenant_id: str
    user_id: str
    thread_id: str

    def covers(self, identity: Identity, thread_id: str) -> bool:
        return (
            self.tenant_id == identity.tenant_id
            and self.user_id == identity.user_id
            and self.thread_id == thread_id
        )


class SourceAuthority:
    def __init__(self, vectors: VectorRepository, policy: PolicyEngine) -> None:
        self._vectors = vectors
        self._policy = policy

    async def unreadable(self, identity: Identity, doc_ids: Iterable[str]) -> frozenset[str]:
        """The subset of `doc_ids` the caller may not read right now (hidden, reclassified,
        re-scoped, above the current clearance, or deleted)."""
        wanted = frozenset(doc_ids)
        if not wanted:
            return frozenset()
        visible = await self._vectors.visible_doc_ids(
            identity.tenant_id, sorted(wanted), scope=self._policy.scope_for(identity)
        )
        return wanted - visible

    async def authorize_continuation(
        self, identity: Identity, thread_id: str, doc_ids: Iterable[str]
    ) -> ContinuationGrant:
        """The grant, or ThreadStaleError (409 THREAD_STALE) when any source is unreadable. The
        body is the same whatever the cause and never names a document."""
        if await self.unreadable(identity, doc_ids):
            raise ThreadStaleError(THREAD_STALE_MESSAGE)
        return ContinuationGrant(identity.tenant_id, identity.user_id, thread_id)
