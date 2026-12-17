"""The permission re-check. Every leg already filtered inside its query; this stage proves it:
a candidate whose tenant or attributes the caller's scope does not allow is dropped and counted
(fail-closed). The count should always be zero. The scope carries the tenant but the document
attributes do not, so the tenant check stays here."""

from collections.abc import Sequence

from rag_harness_service.authz.predicate import DocAttributes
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
            elif not request.scope.allows(
                DocAttributes(chunk.classification, chunk.department, chunk.region, chunk.tags)
            ):
                dropped["classification"] = dropped.get("classification", 0) + 1
            else:
                kept.append(candidate)
        return FilterResult(kept=kept, dropped=dropped)
