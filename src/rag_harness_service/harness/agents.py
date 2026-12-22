"""Graph nodes. Each factory closes over HarnessDeps; per-invocation data comes from
`runtime.context` (never checkpointed) and from state.

No `from __future__ import annotations` here: LangGraph reads node signatures at runtime
(it injects `runtime` by its `Runtime[...]` annotation).

Rules enforced here:
- Only `synthesize` and `compact_history` call a chat model; neither contains `interrupt()`.
- `approval` is the only node with `interrupt()` and it is outside any try block.
- The synthesize node appends the model-RETURNED AIMessage (same id as the streamed chunks) so
  streaming never emits the answer twice.
"""

import logging
from collections.abc import Mapping
from typing import Any, Final

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.runtime import Runtime
from langgraph.types import interrupt

from rag_harness_service.core.exceptions import ConfigurationError, ServiceError
from rag_harness_service.core.observability import telemetry_span
from rag_harness_service.core.safety import verify_citations
from rag_harness_service.core.text import find_nul, strip_nul_deep
from rag_harness_service.gateway.embeddings import embedding_identity
from rag_harness_service.gateway.errors import upstream_failure
from rag_harness_service.harness.context import HarnessContext, HarnessDeps
from rag_harness_service.harness.memory.compaction import (
    count_units,
    split_for_compaction,
    summarize_messages,
)
from rag_harness_service.harness.prompting import (
    build_synthesis_messages,
    message_text,
    prompt_version,
)
from rag_harness_service.harness.retrieval import retrieve_with_diagnostics
from rag_harness_service.harness.state import (
    INSUFFICIENT_CONTEXT_ANSWER,
    ApprovalCandidate,
    ApprovalPayload,
    HarnessState,
)
from rag_harness_service.models.domain import ExecutionMode, TurnStatus
from rag_harness_service.retrieval.contracts import RetrievalDiagnostics

logger = logging.getLogger(__name__)

NOSTREAM_TAG: Final = "nostream"
SNIPPET_CHARS: Final = 200
LEG_NAMES: Final = frozenset({"dense", "lexical", "identifier"})


def require_context(runtime: Runtime[HarnessContext]) -> HarnessContext:
    """Context is not checkpointed: every ainvoke/astream/resume must pass it."""
    if runtime.context is None:
        raise ConfigurationError("graph invoked without a HarnessContext")
    return runtime.context


def with_mode(state: HarnessState, *modes: ExecutionMode) -> list[str]:
    """Read-modify-write of the per-turn mode list (safe: the graph is strictly sequential)."""
    current = list(state["execution_modes"])
    for mode in modes:
        if mode.value not in current:
            current.append(mode.value)
    return current


def legs_run(diagnostics: RetrievalDiagnostics) -> list[str]:
    """The candidate legs that ran to completion (neither skipped nor failed)."""
    return [
        trace.stage
        for trace in diagnostics.stages
        if trace.stage in LEG_NAMES and not trace.skipped and trace.error is None
    ]


def build_approval_payload(state: HarnessState, threshold: float) -> ApprovalPayload:
    """Pure: it re-runs on resume, which is harmless."""
    candidates = [
        ApprovalCandidate(
            doc_id=chunk["doc_id"],
            chunk_id=chunk["chunk_id"],
            score=chunk["score"],
            snippet=chunk["text"][:SNIPPET_CHARS],
        )
        for chunk in state["retrieved"]
    ]
    return ApprovalPayload(
        kind="low_confidence_review",
        question=state["effective_question"],
        confidence=state["confidence"],
        threshold=threshold,
        candidates=candidates,
    )


def make_compact_node(deps: HarnessDeps):
    async def compact_history(
        state: HarnessState, runtime: Runtime[HarnessContext]
    ) -> dict[str, Any]:
        ctx = require_context(runtime)
        messages = state.get("messages", [])
        if not ctx.compaction_enabled:
            return {}
        if count_units(messages) < deps.settings.compaction_trigger_pairs:
            return {}
        to_summarize, _ = split_for_compaction(messages, deps.settings.compaction_keep_pairs)
        if not to_summarize:
            return {}

        alias = deps.settings.chat_alias_fast
        try:
            model = deps.models.chat(alias, temperature=0.0).with_config(tags=[NOSTREAM_TAG])
            breaker = deps.breakers.get(f"chat:{alias}")
            summary = await breaker.call(
                lambda: summarize_messages(
                    model, previous_summary=state.get("summary"), to_summarize=to_summarize
                )
            )
        except Exception:  # compaction is an optimisation: never fail the turn because of it
            logger.warning("history compaction skipped", exc_info=True)
            return {}
        if not summary:  # an empty summary would silently drop history
            logger.warning("history compaction skipped: empty summary")
            return {}
        return {
            "messages": [RemoveMessage(id=m.id) for m in to_summarize if m.id],
            "summary": summary,
            "execution_modes": with_mode(state, ExecutionMode.HISTORY_COMPACTED),
        }

    return compact_history


def make_retrieve_node(deps: HarnessDeps):
    async def retrieve(state: HarnessState, runtime: Runtime[HarnessContext]) -> dict[str, Any]:
        ctx = require_context(runtime)
        result = await retrieve_with_diagnostics(
            deps,
            ctx.identity,
            state["effective_question"],
            top_k=ctx.top_k,
            config=ctx.retrieval,
        )
        chunks = result.chunks
        confidence = result.confidence  # the dense cosine, never a fused or lexical number
        diagnostics = result.diagnostics
        # Empty retrieval never asks a human to review nothing: it goes straight to synthesize.
        needs_review = bool(
            ctx.hitl_enabled
            and chunks
            and not state["hitl_reviewed"]
            and confidence < ctx.hitl_min_confidence
        )
        modes = [ExecutionMode.RETRIEVAL if chunks else ExecutionMode.RETRIEVAL_EMPTY]
        if result.stale_embedding_chunks > 0:
            # Documents the caller can read exist but were embedded with another model/dimension.
            modes.append(ExecutionMode.RETRIEVAL_STALE_EMBEDDINGS)
            logger.warning(
                "%d readable chunk(s) use another embedding "
                "model/dimension (tenant=%s, model=%s); re-ingest to refresh them",
                result.stale_embedding_chunks,
                ctx.identity.tenant_id,
                embedding_identity(deps.settings.embedding_spec),
            )
        public_diagnostics: dict[str, Any] = {}
        if diagnostics is not None:
            public_diagnostics = diagnostics.to_public()
            if len(legs_run(diagnostics)) > 1:
                modes.append(ExecutionMode.RETRIEVAL_HYBRID)
            if diagnostics.stale_analyzer_chunks > 0:
                modes.append(ExecutionMode.RETRIEVAL_STALE_ANALYZER)
                logger.warning(
                    "%d readable chunk(s) were indexed by another analyzer version "
                    "(tenant=%s); re-ingest to refresh them",
                    diagnostics.stale_analyzer_chunks,
                    ctx.identity.tenant_id,
                )
            if diagnostics.degraded_legs:
                modes.append(ExecutionMode.RETRIEVAL_DEGRADED)
        return {
            "retrieved": chunks,
            "confidence": confidence,
            "retrieval_diagnostics": public_diagnostics,
            "needs_review": needs_review,
            "retrieval_attempts": state["retrieval_attempts"] + 1,
            "execution_modes": with_mode(state, *modes),
        }

    return retrieve


def make_approval_node():
    async def approval(state: HarnessState, runtime: Runtime[HarnessContext]) -> dict[str, Any]:
        ctx = require_context(runtime)
        payload = build_approval_payload(state, ctx.hitl_min_confidence)
        # interrupt() works by raising: it must stay OUTSIDE any try block. On resume this node
        # re-runs from its first line; everything above is pure.
        decision = interrupt(payload)

        approved = isinstance(decision, Mapping) and decision.get("approved") is True
        if not approved:
            return {
                "status": TurnStatus.DECLINED.value,
                "answer": None,
                "needs_review": False,
                "hitl_reviewed": True,
                "execution_modes": with_mode(
                    state, ExecutionMode.HITL_REVIEW, ExecutionMode.HITL_DECLINED
                ),
            }

        update: dict[str, Any] = {
            "needs_review": False,
            "hitl_reviewed": True,
            "execution_modes": with_mode(state, ExecutionMode.HITL_REVIEW),
        }
        edited = decision.get("edited_question")  # the service already redacted it
        if isinstance(edited, str) and edited.strip() and edited != state["effective_question"]:
            update["effective_question"] = edited
            update["execution_modes"] = with_mode(
                state, ExecutionMode.HITL_REVIEW, ExecutionMode.HITL_EDITED_QUESTION
            )
        return update

    return approval


def make_synthesize_node(deps: HarnessDeps):
    async def synthesize(state: HarnessState, runtime: Runtime[HarnessContext]) -> dict[str, Any]:
        require_context(runtime)
        question = state["effective_question"]
        chunks = state["retrieved"]
        version = prompt_version()
        skill = deps.skills.load(state["skill"]) if state["skill"] else None
        skill_version = skill.version if skill else None

        if not chunks:
            answer_message = AIMessage(content=INSUFFICIENT_CONTEXT_ANSWER)
            return {
                "messages": [HumanMessage(content=question), answer_message],
                "source_doc_ids": [],
                "answer": INSUFFICIENT_CONTEXT_ANSWER,
                "status": TurnStatus.ANSWERED.value,
                "cited_doc_ids": [],
                "unknown_citations": [],
                "citations_verified": True,
                "prompt_version": version,
                "skill_version": skill_version,
                "execution_modes": with_mode(state, ExecutionMode.INSUFFICIENT_CONTEXT),
            }

        prompt = build_synthesis_messages(
            question=question,
            chunks=chunks,
            history=state.get("messages", []),
            skill=skill,
            summary=state.get("summary"),
        )
        alias = state["model_alias"]
        with telemetry_span("rag.model_call", alias=alias, chunks=len(chunks)):
            try:
                model = deps.models.chat(alias, temperature=0.0)
                breaker = deps.breakers.get(f"chat:{alias}")
                response = await breaker.call(lambda: model.ainvoke(prompt))
            except ServiceError:  # includes CircuitOpenError and unknown-alias errors
                raise
            except Exception as exc:
                raise upstream_failure(exc, alias=alias, what="model call") from exc

        # Append the object the model returned: its id matches the streamed chunks, so the
        # messages-mode node-output emission is deduplicated instead of repeating the answer.
        answer_message = (
            response if isinstance(response, AIMessage) else AIMessage(content=response.content)
        )
        # Model output reaches the checkpoint (jsonb) and the trace: never with a NUL in it.
        cleaned = {
            name: strip_nul_deep(getattr(answer_message, name))
            for name in ("content", "additional_kwargs", "response_metadata")
            if find_nul(getattr(answer_message, name)) is not None
        }
        if cleaned:
            answer_message = answer_message.model_copy(update=cleaned)
        answer = message_text(answer_message)
        with telemetry_span("rag.citation_check") as span:
            check = verify_citations(answer, {chunk["doc_id"] for chunk in chunks})
            span["cited"] = len(check.cited_doc_ids)
            span["unknown_citations"] = len(check.unknown_citations)
            span["verified"] = check.verified
        return {
            "messages": [HumanMessage(content=question), answer_message],
            "source_doc_ids": [chunk["doc_id"] for chunk in chunks],  # with the messages, always
            "answer": answer,
            "status": TurnStatus.ANSWERED.value,
            "cited_doc_ids": list(check.cited_doc_ids),
            "unknown_citations": list(check.unknown_citations),
            "citations_verified": check.verified,
            "prompt_version": version,
            "skill_version": skill_version,
            "execution_modes": with_mode(state, ExecutionMode.SYNTHESIS),
        }

    return synthesize
