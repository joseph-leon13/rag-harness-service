"""The read-path chokepoint: every retrieval (graph node, retrieval-only eval) goes through here.

A thin shim over `retrieval.pipeline.run_retrieval`: it builds the request from the identity (the
one place a request's visibility scope is minted), times and counts the call, and returns the same
public shapes as before.
"""

import time
from dataclasses import dataclass

from rag_harness_service.core.observability import telemetry_span
from rag_harness_service.core.security.identity import Identity
from rag_harness_service.core.telemetry import record_retrieval_duration
from rag_harness_service.harness.context import HarnessDeps
from rag_harness_service.models.domain import RetrievedChunk
from rag_harness_service.retrieval.config import BASELINE_DENSE, RetrievalConfig
from rag_harness_service.retrieval.contracts import RetrievalDiagnostics, RetrievalRequest
from rag_harness_service.retrieval.deps import RetrievalDeps
from rag_harness_service.retrieval.pipeline import run_retrieval


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    chunks: list[RetrievedChunk]
    # Chunks in READABLE documents embedded with another model or dimension (invisible to
    # search). Always counted, over exactly the documents the search may read, so a partly stale
    # tenant is flagged even when other hits came back, and nothing hidden is revealed.
    stale_embedding_chunks: int = 0
    confidence: float = 0.0  # max dense cosine over the chunks; 0.0 when there are none
    diagnostics: RetrievalDiagnostics | None = None


async def retrieve_with_diagnostics(
    deps: HarnessDeps,
    identity: Identity,
    question: str,
    *,
    top_k: int,
    config: RetrievalConfig = BASELINE_DENSE,
    strict: bool = False,
    capture: bool = False,
) -> RetrievalResult:
    started = time.perf_counter()
    outcome = "error"
    try:
        with telemetry_span("rag.retrieve", top_k=top_k) as span:
            result = await _retrieve(
                deps, identity, question, top_k=top_k, config=config, strict=strict, capture=capture
            )
            span["chunks"] = len(result.chunks)
            span["stale_chunks"] = result.stale_embedding_chunks
            outcome = "ok" if result.chunks else "insufficient"
            return result
    finally:
        record_retrieval_duration((time.perf_counter() - started) * 1000, outcome)


async def _retrieve(
    deps: HarnessDeps,
    identity: Identity,
    question: str,
    *,
    top_k: int,
    config: RetrievalConfig,
    strict: bool,
    capture: bool,
) -> RetrievalResult:
    request = RetrievalRequest(
        tenant_id=identity.tenant_id,
        scope=deps.policy.scope_for(identity),
        question=question,
        top_k=top_k,
        config=config,
        capture=capture,
        strict=strict,
    )
    pipeline_deps = RetrievalDeps(
        settings=deps.settings,
        vectors=deps.vectors,
        models=deps.models,
        breakers=deps.breakers,
        profile=deps.profile,
    )
    outcome = await run_retrieval(pipeline_deps, request)
    return RetrievalResult(
        chunks=outcome.chunks,
        stale_embedding_chunks=outcome.diagnostics.stale_embedding_chunks,
        confidence=outcome.confidence,
        diagnostics=outcome.diagnostics,
    )


async def retrieve_chunks(
    deps: HarnessDeps,
    identity: Identity,
    question: str,
    *,
    top_k: int,
    config: RetrievalConfig = BASELINE_DENSE,
) -> list[RetrievedChunk]:
    return (
        await retrieve_with_diagnostics(deps, identity, question, top_k=top_k, config=config)
    ).chunks
