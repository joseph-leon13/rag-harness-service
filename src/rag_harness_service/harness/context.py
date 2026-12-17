"""Per-invocation runtime context, build-time deps, node names and the thread-key chokepoint."""

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Protocol

from langchain_core.runnables import RunnableConfig

from rag_harness_service.authz.engine import PolicyEngine
from rag_harness_service.core.config import Settings
from rag_harness_service.core.exceptions import InvalidRequestError
from rag_harness_service.core.resilience import BreakerRegistry
from rag_harness_service.core.security.identity import Identity
from rag_harness_service.domain_profile.schema import LoadedProfile
from rag_harness_service.gateway.types import ModelProvider
from rag_harness_service.repositories.base import VectorRepository
from rag_harness_service.retrieval.config import BASELINE_DENSE, RetrievalConfig

COMPACT_NODE: Final = "compact_history"
RETRIEVE_NODE: Final = "retrieve"
APPROVAL_NODE: Final = "approval"
SYNTHESIZE_NODE: Final = "synthesize"

THREAD_ID_RE: Final = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
THREAD_SEPARATOR: Final = ":"
USER_HASH_LEN: Final = 16
GRAPH_RECURSION_LIMIT: Final = 12  # longest legal path is 5 supersteps


def internal_thread_id(identity: Identity, thread_id: str) -> str:
    """Checkpointer key `{tenant}:{sha256(user_id)[:16]}:{thread}`: a thread belongs to the
    (tenant, user) pair, so another user (even same tenant) can never reach its state."""
    if not THREAD_ID_RE.fullmatch(thread_id):
        raise InvalidRequestError("invalid thread_id")
    # user_id is arbitrary text: hash it so it cannot inject separators or collide.
    user_hash = hashlib.sha256(identity.user_id.encode("utf-8")).hexdigest()[:USER_HASH_LEN]
    return THREAD_SEPARATOR.join((identity.tenant_id, user_hash, thread_id))


def thread_config(
    identity: Identity, thread_id: str, *, checkpoint_id: str | None = None
) -> RunnableConfig:
    """The ONLY constructor of a graph config.

    A source-scan test forbids 'configurable' elsewhere."""
    configurable: dict[str, str] = {"thread_id": internal_thread_id(identity, thread_id)}
    if checkpoint_id is not None:
        configurable["checkpoint_id"] = checkpoint_id
        # aupdate_state (rewind fork) writes through the checkpointer, whose put() requires it.
        configurable["checkpoint_ns"] = ""
    return {"configurable": configurable, "recursion_limit": GRAPH_RECURSION_LIMIT}


def checkpoint_id_of(config: Mapping[str, Any] | None) -> str | None:
    """Read the checkpoint id back out of a snapshot/update config. This is the only config
    READER, so no other module needs to know the config's key layout."""
    if not config:
        return None
    return config.get("configurable", {}).get("checkpoint_id")


@dataclass(frozen=True, slots=True)
class HarnessContext:
    """Passed as context= on EVERY ainvoke/astream (query, resume, rewind); never checkpointed."""

    identity: Identity
    hitl_enabled: bool
    hitl_min_confidence: float
    compaction_enabled: bool
    top_k: int
    retrieval: RetrievalConfig = BASELINE_DENSE


@dataclass(frozen=True, slots=True)
class Skill:
    name: str
    text: str
    version: str  # f"{name}@{sha256(text)[:12]}"


class SkillLoader(Protocol):
    def load(
        self, name: str
    ) -> Skill: ...  # InvalidRequestError bad name; UnknownSkillError missing
    def names(self) -> list[str]: ...


@dataclass(frozen=True, slots=True)
class HarnessDeps:
    settings: Settings
    vectors: VectorRepository
    models: ModelProvider
    breakers: BreakerRegistry
    skills: SkillLoader
    policy: PolicyEngine  # builds every request's VisibilityScope (harness.retrieval only)
    profile: LoadedProfile | None = None
