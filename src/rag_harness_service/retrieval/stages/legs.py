"""Candidate legs. Each runs one repository search, which filters tenant, document classification
and embedding identity (and the analyzer stamp) INSIDE the query, and turns hits into Candidates.
`dense_score` is the cosine to the query for every leg: confidence never comes from a native
lexical or fused number."""

from collections.abc import Sequence

from rag_harness_service.models.domain import SearchHit
from rag_harness_service.repositories.base import Bm25Params
from rag_harness_service.retrieval.contracts import (
    Candidate,
    LegName,
    ProcessedQuery,
    RetrievalRequest,
)
from rag_harness_service.retrieval.deps import RetrievalDeps


def candidates_from_hits(leg: LegName, hits: Sequence[SearchHit]) -> list[Candidate]:
    candidates: list[Candidate] = []
    for rank, hit in enumerate(hits, start=1):
        if hit.dense_score is None:
            # Falling back to the native score would let a BM25 or identifier count become the
            # HITL confidence: a repository that omits the cosine breaks the contract.
            raise ValueError(f"the {leg} search returned a hit without its dense_score")
        candidates.append(
            Candidate(
                chunk=hit.chunk,
                dense_score=float(hit.dense_score),
                leg_ranks={leg: rank},
                leg_scores={leg: float(hit.score)},
            )
        )
    return candidates


class DenseLeg:
    name: LegName = "dense"

    def __init__(self, deps: RetrievalDeps) -> None:
        self._vectors = deps.vectors

    async def generate(
        self, request: RetrievalRequest, query: ProcessedQuery, *, limit: int
    ) -> list[Candidate]:
        hits = await self._vectors.search(
            request.tenant_id,
            query.embedding,
            embedding_model=query.embedding_model,
            allowed_classifications=request.allowed_classifications,
            top_k=limit,
        )
        return candidates_from_hits(self.name, hits)


class LexicalLeg:
    name: LegName = "lexical"

    def __init__(self, deps: RetrievalDeps) -> None:
        self._vectors = deps.vectors

    async def generate(
        self, request: RetrievalRequest, query: ProcessedQuery, *, limit: int
    ) -> list[Candidate]:
        if query.analyzer_version is None or not query.lexical_terms:
            return []  # nothing to match: no query is sent
        hits = await self._vectors.search_lexical(
            request.tenant_id,
            query.lexical_terms,
            analyzer_version=query.analyzer_version,
            embedding_model=query.embedding_model,
            query_embedding=query.embedding,
            allowed_classifications=request.allowed_classifications,
            top_k=limit,
            params=Bm25Params(k1=request.config.bm25_k1, b=request.config.bm25_b),
        )
        return candidates_from_hits(self.name, hits)


class IdentifierLeg:
    name: LegName = "identifier"

    def __init__(self, deps: RetrievalDeps) -> None:
        self._vectors = deps.vectors

    async def generate(
        self, request: RetrievalRequest, query: ProcessedQuery, *, limit: int
    ) -> list[Candidate]:
        if query.analyzer_version is None or not query.identifiers:
            return []
        hits = await self._vectors.search_identifiers(
            request.tenant_id,
            query.identifiers,
            analyzer_version=query.analyzer_version,
            embedding_model=query.embedding_model,
            query_embedding=query.embedding,
            allowed_classifications=request.allowed_classifications,
            top_k=limit,
        )
        return candidates_from_hits(self.name, hits)
