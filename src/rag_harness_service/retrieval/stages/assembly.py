"""Assembly: the ONLY constructor of RetrievedChunk and the ONLY caller of redact_pii under
retrieval/ (a source-scan test holds both).

Sibling table rows collapse into their parent block once, at the best row's position; the text is
redacted; the list is cut to top_k. `score` is always the dense cosine (it is the HITL confidence
input); the fused and per-leg information rides along in optional keys.
"""

from collections.abc import Sequence

from rag_harness_service.core.observability import telemetry_span
from rag_harness_service.core.safety import redact_pii
from rag_harness_service.models.domain import RetrievedChunk
from rag_harness_service.retrieval.contracts import Candidate, RetrievalRequest
from rag_harness_service.retrieval.deps import RetrievalDeps

LEG_ORDER = ("dense", "lexical", "identifier")


class Assembler:
    def __init__(self, deps: RetrievalDeps) -> None:
        self._vectors = deps.vectors

    async def assemble(
        self, request: RetrievalRequest, candidates: Sequence[Candidate]
    ) -> list[RetrievedChunk]:
        rows = await self._collapse_parents(request, candidates)
        rows = rows[: request.top_k]
        chunks: list[RetrievedChunk] = []
        with telemetry_span("rag.redact", chunks=len(rows)) as span:
            redactions = 0
            for candidate, text in rows:
                redacted = redact_pii(text)
                redactions += sum(redacted.counts.values())
                chunk = RetrievedChunk(
                    chunk_id=candidate.chunk.chunk_id,
                    doc_id=candidate.chunk.doc_id,
                    text=redacted.text,
                    score=float(candidate.dense_score),
                    classification=candidate.chunk.classification.value,
                )
                if candidate.fused_score is not None:
                    chunk["fused_score"] = float(candidate.fused_score)
                chunk["legs"] = [leg for leg in LEG_ORDER if leg in candidate.leg_ranks]
                if candidate.chunk.parent_id is not None:
                    chunk["parent_id"] = candidate.chunk.parent_id
                chunks.append(chunk)
            span["redactions"] = redactions
        return chunks

    async def _collapse_parents(
        self, request: RetrievalRequest, candidates: Sequence[Candidate]
    ) -> list[tuple[Candidate, str]]:
        """(candidate, text) in order. A row with a readable parent block stands for the whole
        block: the best row (first in order) carries it and its siblings are removed."""
        wanted = [
            (c.chunk.doc_id, c.chunk.parent_id) for c in candidates if c.chunk.parent_id is not None
        ]
        if not request.config.collapse_parents or not wanted:
            return [(c, c.chunk.text) for c in candidates]
        parents = await self._vectors.get_parent_blocks(
            request.tenant_id,
            sorted(set(wanted)),
            allowed_classifications=request.allowed_classifications,
        )
        rows: list[tuple[Candidate, str]] = []
        emitted: set[tuple[str, str]] = set()
        for candidate in candidates:
            parent_id = candidate.chunk.parent_id
            block = None if parent_id is None else parents.get((candidate.chunk.doc_id, parent_id))
            if block is None:  # not a table row, or its parent is unreadable: the row stands alone
                rows.append((candidate, candidate.chunk.text))
                continue
            key = (candidate.chunk.doc_id, parent_id)
            if key in emitted:
                continue
            emitted.add(key)
            rows.append((candidate, block))
        return rows
