"""Retrieval-only metrics. Pure functions: no LLM, no I/O."""

from collections.abc import Iterable


def retrieval_precision_recall(
    retrieved_doc_ids: Iterable[str], relevant_doc_ids: Iterable[str]
) -> tuple[float, float | None]:
    """Precision and recall over document ids.

    Retrieved ids are de-duplicated (order preserved) so two chunks of one document count once.
    Nothing retrieved gives precision 0.0. Nothing relevant gives recall None: with no ground
    truth the metric is undefined, and 0.0 or 1.0 would both be a lie.
    """
    retrieved = list(dict.fromkeys(retrieved_doc_ids))
    relevant = set(relevant_doc_ids)
    hits = sum(1 for doc_id in retrieved if doc_id in relevant)
    precision = hits / len(retrieved) if retrieved else 0.0
    recall = hits / len(relevant) if relevant else None
    return precision, recall
