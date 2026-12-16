"""Rerank stage. Only the no-op exists: the order stays as fusion left it."""

from collections.abc import Sequence

from rag_harness_service.retrieval.contracts import Candidate, ProcessedQuery, RetrievalRequest


class NoopReranker:
    name = "none"
    version = "1"

    async def rerank(
        self, request: RetrievalRequest, query: ProcessedQuery, candidates: Sequence[Candidate]
    ) -> list[Candidate]:
        return list(candidates)
