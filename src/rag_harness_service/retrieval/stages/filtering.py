"""The permission re-check. Every leg already filtered inside its query; this stage proves it:
a candidate whose tenant or classification the caller may not read is dropped and counted
(fail-closed). The count should always be zero."""

from collections.abc import Sequence

from rag_harness_service.retrieval.contracts import Candidate, FilterResult, RetrievalRequest


class PermissionFilter:
    name = "verify"

    def apply(self, request: RetrievalRequest, candidates: Sequence[Candidate]) -> FilterResult:
        kept: list[Candidate] = []
        dropped: dict[str, int] = {}
        for candidate in candidates:
            chunk = candidate.chunk
            if chunk.tenant_id != request.tenant_id:
                dropped["tenant"] = dropped.get("tenant", 0) + 1
            elif chunk.classification not in request.allowed_classifications:
                dropped["classification"] = dropped.get("classification", 0) + 1
            else:
                kept.append(candidate)
        return FilterResult(kept=kept, dropped=dropped)
