"""Ranking metrics over document rankings (trec_eval / BEIR conventions). Pure: no I/O, no LLM.

A ranking is a list of UNIQUE document ids, best first (`dedupe_doc_ranking` builds one from chunk
hits). `Qrels` maps a document id to a graded judgment; a document is relevant iff `rel >= 1`.
A metric that is undefined for a query (no relevant judgment) is `None`, never 0.0 or 1.0: the
aggregate is the mean over queries with a defined value, and the excluded ones are counted. This
deliberately differs from BEIR, which averages only over the queries pytrec_eval returns.
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Final

from rag_harness_service.evals.schemas import K_VALUES, Metric

Qrels = Mapping[str, int]

MRR_K: Final = 10
NDCG_K: Final = 10
MAP_K: Final = 100


def dedupe_doc_ranking(chunk_doc_ids: Iterable[str], *, limit: int) -> list[str]:
    """Document ranking from chunk hits: first occurrence wins, at most `limit` documents."""
    if limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")
    unique: dict[str, None] = {}
    for doc_id in chunk_doc_ids:
        if doc_id not in unique:
            unique[doc_id] = None
            if len(unique) == limit:
                break
    return list(unique)


def _relevant_ids(qrels: Qrels) -> set[str]:
    return {doc_id for doc_id, rel in qrels.items() if rel >= 1}


def _checked(ranking: Sequence[str], k: int | None) -> Sequence[str]:
    """The top `k` of a ranking, refusing a ranking that repeats a document (it would inflate
    recall past 1.0)."""
    if k is not None and k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if len(set(ranking)) != len(ranking):
        raise ValueError("a ranking must list each document once")
    return ranking if k is None else ranking[:k]


def hit_at_k(ranking: Sequence[str], qrels: Qrels, k: int) -> float:
    relevant = _relevant_ids(qrels)
    return 1.0 if any(doc_id in relevant for doc_id in _checked(ranking, k)) else 0.0


def recall_at_k(ranking: Sequence[str], qrels: Qrels, k: int) -> float | None:
    relevant = _relevant_ids(qrels)
    if not relevant:
        return None
    found = sum(1 for doc_id in _checked(ranking, k) if doc_id in relevant)
    return found / len(relevant)


def precision_at_k(ranking: Sequence[str], qrels: Qrels, k: int) -> float:
    """trec_eval P@k: divides by k even when fewer than k documents were retrieved."""
    relevant = _relevant_ids(qrels)
    found = sum(1 for doc_id in _checked(ranking, k) if doc_id in relevant)
    return found / k


def reciprocal_rank(ranking: Sequence[str], qrels: Qrels, k: int | None = None) -> float:
    relevant = _relevant_ids(qrels)
    for rank, doc_id in enumerate(_checked(ranking, k), start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def average_precision(ranking: Sequence[str], qrels: Qrels, k: int | None = None) -> float | None:
    """AP divided by the TOTAL number of relevant documents R, not by min(R, k) (trec_eval map)."""
    relevant = _relevant_ids(qrels)
    if not relevant:
        return None
    found = 0
    total = 0.0
    for rank, doc_id in enumerate(_checked(ranking, k), start=1):
        if doc_id in relevant:
            found += 1
            total += found / rank
    return total / len(relevant)


def ndcg_at_k(ranking: Sequence[str], qrels: Qrels, k: int) -> float | None:
    """Linear gain (`rel`, not `2**rel - 1`) with a log2(rank + 1) discount, the pytrec_eval
    convention. The ideal DCG is taken over ALL `rel >= 1` judgments, not just those retrieved."""
    grades = sorted((rel for rel in qrels.values() if rel >= 1), reverse=True)
    if not grades:
        return None
    dcg = sum(
        qrels.get(doc_id, 0) / math.log2(rank + 1)
        for rank, doc_id in enumerate(_checked(ranking, k), start=1)
        if qrels.get(doc_id, 0) >= 1
    )
    ideal = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(grades[:k], start=1))
    return dcg / ideal


def precision_recall_doc_level(
    retrieved: Iterable[str], relevant: Iterable[str]
) -> tuple[float, float | None]:
    """Precision and recall over document ids (the `/eval` API's semantics).

    Retrieved ids are de-duplicated (order preserved) so two chunks of one document count once.
    Nothing retrieved gives precision 0.0. Nothing relevant gives recall None: with no ground
    truth the metric is undefined, and 0.0 or 1.0 would both be a lie.
    """
    retrieved_ids = list(dict.fromkeys(retrieved))
    relevant_ids = set(relevant)
    hits = sum(1 for doc_id in retrieved_ids if doc_id in relevant_ids)
    precision = hits / len(retrieved_ids) if retrieved_ids else 0.0
    recall = hits / len(relevant_ids) if relevant_ids else None
    return precision, recall


def all_n_correct_rate(attempts: Mapping[str, Sequence[bool]]) -> float:
    """Share of queries answered correctly on EVERY attempt (the strict repeat-consistency rate).
    A query with no attempt is a caller bug, not a failure: refuse rather than count it."""
    if not attempts:
        return 0.0
    empty = sorted(query_id for query_id, runs in attempts.items() if not runs)
    if empty:
        raise ValueError(f"queries with no attempts: {empty[:5]}")
    return sum(1 for runs in attempts.values() if all(runs)) / len(attempts)


def compute_item_metrics(ranking: Sequence[str], qrels: Qrels) -> dict[Metric, float | None]:
    """Every per-query metric a run records: hit, recall, precision and ndcg at each of
    `K_VALUES`, plus mrr@10 and map@100. `None` where the query has no relevant judgment."""
    defined = bool(_relevant_ids(qrels))
    metrics: dict[Metric, float | None] = {}
    for k in K_VALUES:
        metrics[f"hit@{k}"] = hit_at_k(ranking, qrels, k) if defined else None
        metrics[f"recall@{k}"] = recall_at_k(ranking, qrels, k)
        metrics[f"precision@{k}"] = precision_at_k(ranking, qrels, k) if defined else None
        metrics[f"ndcg@{k}"] = ndcg_at_k(ranking, qrels, k)
    metrics[f"mrr@{MRR_K}"] = reciprocal_rank(ranking, qrels, MRR_K) if defined else None
    metrics[f"map@{MAP_K}"] = average_precision(ranking, qrels, MAP_K)
    return metrics
