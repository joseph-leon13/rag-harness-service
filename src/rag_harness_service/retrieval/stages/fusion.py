"""Fusion: one leg passes through unchanged; several are merged by unweighted reciprocal rank
fusion."""

from collections.abc import Mapping, Sequence
from dataclasses import replace

from rag_harness_service.retrieval.contracts import Candidate


class RrfFuser:
    def fuse(self, legs: Mapping[str, Sequence[Candidate]], *, rrf_k: int) -> list[Candidate]:
        if len(legs) == 1:
            return list(next(iter(legs.values())))
        merged: dict[tuple[str, str], Candidate] = {}
        scores: dict[tuple[str, str], float] = {}
        for (
            candidates
        ) in legs.values():  # legs arrive in the fixed order dense, lexical, identifier
            for candidate in candidates:
                key = candidate.key
                scores[key] = scores.get(key, 0.0) + 1.0 / (
                    rrf_k + min(candidate.leg_ranks.values())
                )
                first = merged.get(key)
                if first is None:
                    merged[key] = candidate
                else:
                    merged[key] = replace(
                        first,
                        leg_ranks={**first.leg_ranks, **candidate.leg_ranks},
                        leg_scores={**first.leg_scores, **candidate.leg_scores},
                    )
        fused = [replace(merged[key], fused_score=scores[key]) for key in merged]
        fused.sort(key=lambda c: (-(c.fused_score or 0.0), c.chunk.chunk_id, c.chunk.doc_id))
        return fused
