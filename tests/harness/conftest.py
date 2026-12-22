"""Slice C fixtures: a fully wired in-memory harness stack with scripted models.

Everything real except the models and embeddings (tests.fakes) and the persistence (in-memory).
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from rag_harness_service.core.config import Settings
from rag_harness_service.core.flags import (
    FeatureFlags,
    FlagName,
    InMemoryFlagStore,
    default_flag_values,
)
from rag_harness_service.core.resilience import BreakerRegistry
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.domain_profile.schema import LoadedProfile
from rag_harness_service.harness.context import (
    SYNTHESIZE_NODE,
    HarnessContext,
    HarnessDeps,
    thread_config,
)
from rag_harness_service.harness.graph import build_graph
from rag_harness_service.harness.memory.episodic import InMemoryEpisodicMemory
from rag_harness_service.harness.skills.loader import FileSkillLoader
from rag_harness_service.models.domain import ChunkRecord
from rag_harness_service.repositories.memory import (
    InMemoryBlobStore,
    InMemoryJobRepository,
    InMemoryTraceRepository,
    InMemoryVectorRepository,
)
from rag_harness_service.services.rag import RagService
from tests.authzhelpers import default_engine
from tests.fakes import FakeModelProvider, HashingEmbeddings, ScriptedChatModel, make_settings

DOC_TEXT = "alpha beta gamma delta"
LOW_CONFIDENCE_QUESTION = "alpha zeta eta theta"  # cosine 0.25 against DOC_TEXT (< 0.35)
HIGH_CONFIDENCE_QUESTION = "alpha beta gamma delta"  # cosine 1.0


def make_identity(
    tenant_id: str = "tenant-a",
    user_id: str = "user-1",
    clearance: Classification = Classification.INTERNAL,
) -> Identity:
    return Identity(tenant_id=tenant_id, user_id=user_id, clearance=clearance)


def make_context(identity: Identity, settings: Settings, **overrides: Any) -> HarnessContext:
    values: dict[str, Any] = {
        "identity": identity,
        "hitl_enabled": True,
        "hitl_min_confidence": settings.hitl_min_confidence,
        "compaction_enabled": True,
        "top_k": settings.retrieval_top_k,
    }
    values.update(overrides)
    return HarnessContext(**values)


@dataclass
class Stack:
    settings: Settings
    provider: FakeModelProvider
    embeddings: HashingEmbeddings
    synth: ScriptedChatModel
    fast: ScriptedChatModel
    vectors: InMemoryVectorRepository
    jobs: InMemoryJobRepository
    blobs: InMemoryBlobStore
    traces: InMemoryTraceRepository
    episodic: InMemoryEpisodicMemory
    flag_store: InMemoryFlagStore
    flags: FeatureFlags
    deps: HarnessDeps
    graph: Any
    service: RagService
    saver: BaseCheckpointSaver = field(default_factory=InMemorySaver)

    async def seed(
        self,
        doc_id: str,
        text: str = DOC_TEXT,
        *,
        tenant_id: str = "tenant-a",
        classification: Classification = Classification.INTERNAL,
    ) -> None:
        vector = tuple(self.embeddings._vec(text))
        await self.vectors.upsert_document(
            tenant_id,
            doc_id,
            [
                ChunkRecord(
                    tenant_id=tenant_id,
                    doc_id=doc_id,
                    chunk_id=f"{doc_id}#00000",
                    text=text,
                    embedding=vector,
                    classification=classification,
                    embedding_model="embed",
                )
            ],
            owner_user_id="user-1",
            source_name=f"{doc_id}.txt",
        )

    async def seed_pairs(self, identity: Identity, thread_id: str, pairs: int) -> list[str]:
        """Pre-load `pairs` complete human/AI pairs as if they were earlier turns."""
        messages: list[BaseMessage] = []
        for index in range(pairs):
            messages.append(HumanMessage(content=f"old question {index}"))
            messages.append(AIMessage(content=f"old answer {index}"))
        await self.graph.aupdate_state(
            thread_config(identity, thread_id), {"messages": messages}, as_node=SYNTHESIZE_NODE
        )
        return [f"old question {i}" for i in range(pairs)]

    async def disable_flag(self, name: FlagName) -> None:
        await self.flag_store.set(name, False)

    def config(self, identity: Identity, thread_id: str, **kwargs: Any):
        return thread_config(identity, thread_id, **kwargs)


StackFactory = Callable[..., Stack]


@pytest.fixture
def stack_factory() -> StackFactory:
    def build(
        *,
        synth_responder: Callable[[list[BaseMessage]], str] | None = None,
        fast_responder: Callable[[list[BaseMessage]], str] | None = None,
        synth_fail_with: Exception | None = None,
        synth_model_name: str | None = None,
        fast_fail_with: Exception | None = None,
        hitl: bool = False,
        saver: BaseCheckpointSaver | None = None,
        profile: LoadedProfile | None = None,
        **setting_overrides: Any,
    ) -> Stack:
        # HITL is opt-in so unrelated tests never stop at a low-confidence review.
        setting_overrides.setdefault("enable_hitl_low_confidence", hitl)
        # The service default is hybrid, and the lexical leg needs a loaded profile. A stack
        # built without one is the dense-only stack; pass a profile (and ingest postings) to
        # exercise the hybrid path.
        if profile is None:
            setting_overrides.setdefault("retrieval_lexical_enabled", False)
        settings = make_settings(**setting_overrides)
        synth_kwargs: dict[str, Any] = {
            "fail_with": synth_fail_with,
            "model_name": synth_model_name,
        }
        if synth_responder is not None:
            synth_kwargs["responder"] = synth_responder
        fast_kwargs: dict[str, Any] = {
            "responder": fast_responder or (lambda _m: "rolling summary of old turns"),
            "fail_with": fast_fail_with,
        }
        synth = ScriptedChatModel(**synth_kwargs)
        fast = ScriptedChatModel(**fast_kwargs)
        embeddings = HashingEmbeddings()
        provider = FakeModelProvider(chat={"smart": synth, "fast": fast}, embeddings=embeddings)
        blobs = InMemoryBlobStore()
        jobs = InMemoryJobRepository(uploads=blobs)
        vectors = InMemoryVectorRepository(jobs=jobs)
        saver = saver if saver is not None else InMemorySaver()
        deps = HarnessDeps(
            settings=settings,
            vectors=vectors,
            models=provider,
            breakers=BreakerRegistry(
                failure_threshold=settings.breaker_failure_threshold,
                reset_timeout_s=settings.breaker_reset_seconds,
            ),
            skills=FileSkillLoader(),
            policy=default_engine(),
            profile=profile,
        )
        graph = build_graph(deps, saver)
        flag_store = InMemoryFlagStore()
        flags = FeatureFlags(flag_store, default_flag_values(settings))
        traces = InMemoryTraceRepository()
        episodic = InMemoryEpisodicMemory()
        service = RagService(graph=graph, deps=deps, traces=traces, episodic=episodic, flags=flags)
        return Stack(
            settings=settings,
            provider=provider,
            embeddings=embeddings,
            synth=synth,
            fast=fast,
            vectors=vectors,
            jobs=jobs,
            blobs=blobs,
            traces=traces,
            episodic=episodic,
            flag_store=flag_store,
            flags=flags,
            deps=deps,
            graph=graph,
            service=service,
            saver=saver,
        )

    return build
