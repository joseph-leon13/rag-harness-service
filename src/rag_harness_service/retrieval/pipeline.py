"""The retrieval pipeline: the ONLY orchestrator of the stages and the ONLY place stage timings
are taken. Every stage in STAGE_ORDER leaves exactly one StageTrace, a skipped one included.

query -> dense / lexical / identifier legs -> fusion -> verify -> rerank -> diversity -> assembly.
An optional leg (lexical or identifier beside a dense leg) that raises is logged, recorded as
degraded and served without; a request marked strict raises instead.
"""

import logging
import time
from collections.abc import Sequence

from rag_harness_service.core.exceptions import ConfigurationError
from rag_harness_service.retrieval.config import digest
from rag_harness_service.retrieval.contracts import (
    Candidate,
    CandidateGenerator,
    RetrievalDiagnostics,
    RetrievalOutcome,
    RetrievalRequest,
    StageTrace,
)
from rag_harness_service.retrieval.deps import RetrievalDeps
from rag_harness_service.retrieval.stages.assembly import Assembler
from rag_harness_service.retrieval.stages.diversity import DiversityFilter
from rag_harness_service.retrieval.stages.filtering import PermissionFilter
from rag_harness_service.retrieval.stages.fusion import RrfFuser
from rag_harness_service.retrieval.stages.legs import DenseLeg, IdentifierLeg, LexicalLeg
from rag_harness_service.retrieval.stages.query import QueryStage
from rag_harness_service.retrieval.stages.rerank import NoopReranker

logger = logging.getLogger(__name__)


def _ids(candidates: Sequence[Candidate]) -> tuple[str, ...]:
    return tuple(candidate.chunk.chunk_id for candidate in candidates)


def _require_profile(deps: RetrievalDeps, request: RetrievalRequest) -> None:
    config = request.config
    if not (config.lexical or config.identifier):
        return
    if deps.profile is None:
        raise ConfigurationError("lexical or identifier retrieval needs a loaded domain profile")
    if config.identifier and not deps.profile.profile.identifiers:
        raise ConfigurationError("identifier retrieval needs a profile with identifier specs")


async def run_retrieval(deps: RetrievalDeps, request: RetrievalRequest) -> RetrievalOutcome:
    _require_profile(deps, request)
    config = request.config
    started = time.perf_counter()
    traces: list[StageTrace] = []

    def record(
        stage: str,
        began: float,
        n_in: int,
        out: Sequence[Candidate] | None,
        *,
        n_out: int | None = None,
        skipped: bool = False,
        error: str | None = None,
        dropped: dict[str, int] | None = None,
    ) -> None:
        traces.append(
            StageTrace(
                stage=stage,
                duration_ms=(time.perf_counter() - began) * 1000,
                n_in=n_in,
                n_out=len(out) if out is not None and n_out is None else (n_out or 0),
                skipped=skipped,
                error=error,
                dropped=dropped or {},
                captured=_ids(out) if request.capture and out is not None else None,
            )
        )

    # ---- query
    began = time.perf_counter()
    query = await QueryStage(deps).process(request)
    record("query", began, 1, None, n_out=1)

    # ---- candidate legs
    limit = max(config.candidate_k, request.top_k)
    legs: dict[str, list[Candidate]] = {}
    degraded: list[str] = []
    generators: tuple[CandidateGenerator, ...] = (
        DenseLeg(deps),
        LexicalLeg(deps),
        IdentifierLeg(deps),
    )
    for generator in generators:
        began = time.perf_counter()
        if generator.name not in config.legs:
            record(generator.name, began, 0, [], skipped=True)
            continue
        try:
            found = await generator.generate(request, query, limit=limit)
        except Exception as exc:
            if generator.name == "dense" or not config.dense:
                raise  # the leg the answer depends on: never served without it
            logger.error(
                "retrieval leg %s failed; serving without it", generator.name, exc_info=True
            )
            degraded.append(generator.name)
            record(generator.name, began, 0, [], error=type(exc).__name__)
            if request.strict:
                raise
            continue
        legs[generator.name] = found
        record(generator.name, began, 0, found)

    # ---- fusion
    began = time.perf_counter()
    fused = RrfFuser().fuse(legs, rrf_k=config.rrf_k)
    record(
        "fusion",
        began,
        sum(len(found) for found in legs.values()),
        fused,
        skipped=len(legs) < 2,  # fewer than two legs ran: nothing to fuse
    )

    # ---- verify
    began = time.perf_counter()
    verdict = PermissionFilter().apply(request, fused)
    violations = sum(verdict.dropped.values())
    if violations:
        logger.error(
            "retrieval dropped %d candidate(s) outside the caller's tenant or clearance "
            "(tenant=%s)",
            violations,
            request.tenant_id,
        )
    record("verify", began, len(fused), verdict.kept, dropped=dict(verdict.dropped))

    # ---- rerank
    began = time.perf_counter()
    reranker = NoopReranker()
    reranked = await reranker.rerank(request, query, verdict.kept)
    record("rerank", began, len(verdict.kept), reranked, skipped=config.rerank == reranker.name)

    # ---- diversity
    began = time.perf_counter()
    diversify = (
        config.near_duplicate_cosine is not None
        or config.max_chunks_per_doc is not None
        or config.mmr_lambda is not None
    )
    if diversify:
        varied = DiversityFilter().apply(request, reranked)
        record("diversity", began, len(reranked), varied.kept, dropped=dict(varied.dropped))
        survivors = varied.kept
    else:
        record("diversity", began, len(reranked), reranked, skipped=True)
        survivors = reranked

    # ---- assembly
    began = time.perf_counter()
    chunks = await Assembler(deps).assemble(request, survivors)
    traces.append(
        StageTrace(
            stage="assembly",
            duration_ms=(time.perf_counter() - began) * 1000,
            n_in=len(survivors),
            n_out=len(chunks),
            captured=tuple(chunk["chunk_id"] for chunk in chunks) if request.capture else None,
        )
    )

    # ---- diagnostics counted after the answer is known
    # Never conditional on the hits: the call, and its cost, must not depend on what exists.
    stale_embeddings = await deps.vectors.count_stale_embeddings(
        request.tenant_id,
        embedding_model=query.embedding_model,
        embedding_dim=len(query.embedding),
        allowed_classifications=request.allowed_classifications,
    )
    stale_analyzer = 0
    if (
        query.analyzer_version is not None
        and query.lexical_terms
        and "lexical" in legs
        and not legs["lexical"]
    ):
        stale_analyzer = await deps.vectors.count_stale_analyzer(
            request.tenant_id,
            analyzer_version=query.analyzer_version,
            embedding_model=query.embedding_model,
            embedding_dim=len(query.embedding),
            allowed_classifications=request.allowed_classifications,
        )

    profile = deps.profile
    diagnostics = RetrievalDiagnostics(
        config_hash=digest(
            {
                "retrieval": config.canonical(),
                "profile": profile.checksum if profile is not None else None,
                "analyzer": query.analyzer_version,
                "embedding": query.embedding_model,
            }
        ),
        total_ms=(time.perf_counter() - started) * 1000,
        stages=tuple(traces),
        stale_embedding_chunks=stale_embeddings,
        stale_analyzer_chunks=stale_analyzer,
        degraded_legs=tuple(degraded),
        permission_violations=violations,
    )
    return RetrievalOutcome(
        chunks=chunks,
        confidence=max((chunk["score"] for chunk in chunks), default=0.0),
        diagnostics=diagnostics,
    )
