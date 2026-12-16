"""Diversity: drop redundant candidates, cap chunks per document, optionally reorder by MMR.

Runs only when a diversity knob is set (the flag turns the knobs off together), so the default
configuration never reaches it. Steps, in order: exact normalized-text duplicates (first wins),
near duplicates by embedding cosine, the per-document cap, then MMR over what is left.
"""

import math
from collections.abc import Sequence

import numpy as np

from rag_harness_service.retrieval.contracts import Candidate, FilterResult, RetrievalRequest

# MMR is quadratic in what it orders: it picks only as many as the request can return, and the
# rest keep their incoming order behind them.
_MMR_FLOOR = 10


def normalized_text(text: str) -> str:
    return " ".join(text.casefold().split())


def _unit_vectors(candidates: Sequence[Candidate]) -> np.ndarray | None:
    """Row-normalized embeddings, or None when a candidate has none (nothing to compare)."""
    if any(not candidate.chunk.embedding for candidate in candidates):
        return None
    matrix = np.asarray([candidate.chunk.embedding for candidate in candidates], dtype=float)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0  # a zero vector has no direction: it is similar to nothing
    return matrix / norms


class DiversityFilter:
    name = "diversity"

    def apply(self, request: RetrievalRequest, candidates: Sequence[Candidate]) -> FilterResult:
        config = request.config
        dropped: dict[str, int] = {}

        seen_text: set[str] = set()
        unique: list[Candidate] = []
        for candidate in candidates:
            text = normalized_text(candidate.chunk.text)
            if text in seen_text:
                dropped["duplicate"] = dropped.get("duplicate", 0) + 1
            else:
                seen_text.add(text)
                unique.append(candidate)
        kept = unique

        if config.near_duplicate_cosine is not None and kept:
            kept = self._drop_near_duplicates(kept, config.near_duplicate_cosine, dropped)

        if config.max_chunks_per_doc is not None:
            per_doc: dict[str, int] = {}
            capped: list[Candidate] = []
            for candidate in kept:
                count = per_doc.get(candidate.chunk.doc_id, 0)
                if count >= config.max_chunks_per_doc:
                    dropped["per_document"] = dropped.get("per_document", 0) + 1
                    continue
                per_doc[candidate.chunk.doc_id] = count + 1
                capped.append(candidate)
            kept = capped

        if config.mmr_lambda is not None and len(kept) > 1:
            kept = self._mmr(kept, config.mmr_lambda, max(request.top_k, _MMR_FLOOR))
        return FilterResult(kept=kept, dropped=dropped)

    @staticmethod
    def _drop_near_duplicates(
        candidates: list[Candidate], threshold: float, dropped: dict[str, int]
    ) -> list[Candidate]:
        vectors = _unit_vectors(candidates)
        if vectors is None:
            return candidates
        kept_rows: list[int] = []
        for row in range(len(candidates)):
            if kept_rows and float(np.max(vectors[kept_rows] @ vectors[row])) >= threshold:
                dropped["near_duplicate"] = dropped.get("near_duplicate", 0) + 1
            else:
                kept_rows.append(row)
        return [candidates[row] for row in kept_rows]

    @staticmethod
    def _mmr(candidates: list[Candidate], lam: float, take: int) -> list[Candidate]:
        vectors = _unit_vectors(candidates)
        if vectors is None:
            return candidates
        remaining = list(range(len(candidates)))
        chosen: list[int] = []
        while remaining and len(chosen) < take:
            best_row, best_value = remaining[0], -math.inf
            for row in remaining:  # incoming order breaks ties: the first maximum wins
                redundancy = float(np.max(vectors[chosen] @ vectors[row])) if chosen else 0.0
                value = lam * candidates[row].dense_score - (1.0 - lam) * redundancy
                if value > best_value:
                    best_row, best_value = row, value
            chosen.append(best_row)
            remaining.remove(best_row)
        return [candidates[row] for row in chosen + remaining]
