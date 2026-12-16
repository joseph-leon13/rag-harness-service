"""Ranking metrics against hand-computed values (EXPECTED_METRICS.json) and the conventions that
separate trec_eval from look-alikes."""

import json
import math
from pathlib import Path

import pytest

from rag_harness_service.evals.metrics.ranking import (
    all_n_correct_rate,
    average_precision,
    compute_item_metrics,
    dedupe_doc_ranking,
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    precision_recall_doc_level,
    recall_at_k,
    reciprocal_rank,
)

EXPECTED = json.loads((Path(__file__).parent / "EXPECTED_METRICS.json").read_text("utf-8"))
CASES = {case["name"]: case for case in EXPECTED["cases"]}


def _compute(name: str, ranking: list[str], qrels: dict[str, int]) -> float | None:
    kind, _, cutoff = name.partition("@")
    k = int(cutoff)
    if kind == "hit":
        return hit_at_k(ranking, qrels, k)
    if kind == "recall":
        return recall_at_k(ranking, qrels, k)
    if kind == "precision":
        return precision_at_k(ranking, qrels, k)
    if kind == "ndcg":
        return ndcg_at_k(ranking, qrels, k)
    if kind == "mrr":
        return reciprocal_rank(ranking, qrels, k)
    if kind == "map":
        return average_precision(ranking, qrels, k)
    if kind == "ap":
        return average_precision(ranking, qrels, k)
    raise AssertionError(name)


def _same(actual: float | None, expected: float | None) -> bool:
    if expected is None or actual is None:
        return actual is expected
    return math.isclose(actual, expected, abs_tol=1e-9)


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_every_metric_matches_the_hand_computed_value(case_name: str) -> None:
    case = CASES[case_name]
    wrong = {
        metric: (_compute(metric, case["ranking"], case["qrels"]), expected)
        for metric, expected in case["expected"].items()
        # hit, precision and mrr are plain floats per query; only compute_item_metrics nulls them
        if not (expected is None and metric.split("@")[0] in {"hit", "precision", "mrr"})
        and not _same(_compute(metric, case["ranking"], case["qrels"]), expected)
    }

    assert wrong == {}


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_compute_item_metrics_agrees_with_the_fixture(case_name: str) -> None:
    case = CASES[case_name]

    metrics = compute_item_metrics(case["ranking"], case["qrels"])

    assert {m: v for m, v in metrics.items() if not _same(v, case["expected"][m])} == {}
    assert set(metrics) == {m for m in case["expected"] if m != "ap@2"}


def test_graded_ndcg_uses_linear_gain_not_exponential() -> None:
    # c (grade 2) at rank 3 and e (grade 1) at rank 5, ideal [3, 2, 1]:
    # (2/log2(4) + 1/log2(6)) / (3/log2(2) + 2/log2(3) + 1/log2(4))
    value = ndcg_at_k(list("abcdef"), {"c": 2, "e": 1, "x": 3}, 10)

    assert value == pytest.approx(0.29124185733624136, abs=1e-12)
    exponential = (3 / math.log2(4) + 1 / math.log2(6)) / (
        7 / math.log2(2) + 3 / math.log2(3) + 1 / math.log2(4)
    )
    assert value != pytest.approx(exponential, abs=1e-3)


def test_ideal_dcg_counts_judged_documents_that_were_never_retrieved() -> None:
    # one of two relevant documents retrieved first: ndcg is below 1 because the ideal holds both
    assert ndcg_at_k(["a"], {"a": 1, "b": 1}, 10) == pytest.approx(1 / (1 + 1 / math.log2(3)))


def test_precision_divides_by_k_even_when_fewer_documents_came_back() -> None:
    assert precision_at_k(["a"], {"a": 1}, 5) == pytest.approx(0.2)
    assert precision_at_k([], {"a": 1}, 3) == 0.0


def test_map_divides_by_the_total_relevant_count_not_by_min_of_r_and_k() -> None:
    # R = 3, both retrieved documents relevant, cut at 2: (1/1 + 2/2) / 3, not / min(3, 2)
    assert average_precision(["a", "b"], {"a": 1, "b": 1, "c": 1}, 2) == pytest.approx(2 / 3)


def test_recall_hit_ndcg_and_map_are_none_when_nothing_is_relevant() -> None:
    qrels = {"a": 0}

    assert recall_at_k(["a"], qrels, 10) is None
    assert ndcg_at_k(["a"], qrels, 10) is None
    assert average_precision(["a"], qrels) is None
    assert recall_at_k(["a"], {}, 10) is None
    assert set(compute_item_metrics(["a"], qrels).values()) == {None}


def test_a_negative_judgment_is_not_relevant() -> None:
    assert hit_at_k(["a"], {"a": -1}, 1) == 0.0
    assert recall_at_k(["a"], {"a": -1, "b": 1}, 5) == 0.0


def test_reciprocal_rank_stops_at_the_cutoff() -> None:
    ranking = ["a", "b", "c"]

    assert reciprocal_rank(ranking, {"c": 1}) == pytest.approx(1 / 3)
    assert reciprocal_rank(ranking, {"c": 1}, 2) == 0.0
    assert reciprocal_rank(ranking, {"x": 1}) == 0.0


def test_a_ranking_that_repeats_a_document_is_refused() -> None:
    with pytest.raises(ValueError, match="once"):
        recall_at_k(["a", "a"], {"a": 1}, 5)


@pytest.mark.parametrize("k", [0, -1])
def test_a_cutoff_below_one_is_refused(k: int) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        precision_at_k(["a"], {"a": 1}, k)


def test_dedupe_keeps_first_occurrence_order_and_limit() -> None:
    chunks = ["b", "a", "b", "c", "a", "d"]

    assert dedupe_doc_ranking(chunks, limit=10) == ["b", "a", "c", "d"]
    assert dedupe_doc_ranking(chunks, limit=2) == ["b", "a"]
    assert dedupe_doc_ranking(iter(chunks), limit=3) == ["b", "a", "c"]
    assert dedupe_doc_ranking([], limit=3) == []


def test_dedupe_refuses_a_limit_below_one() -> None:
    with pytest.raises(ValueError, match="limit"):
        dedupe_doc_ranking(["a"], limit=0)


@pytest.mark.parametrize(
    ("retrieved", "relevant", "expected"),
    [
        (["a", "a", "a", "x"], ["a"], (0.5, 1.0)),
        ([], ["a"], (0.0, 0.0)),
        (["a"], [], (0.0, None)),
        (["a", "b"], ["a", "a", "b", "c"], (1.0, 2 / 3)),
    ],
)
def test_doc_level_precision_recall_keeps_the_api_semantics(
    retrieved: list[str], relevant: list[str], expected: tuple[float, float | None]
) -> None:
    precision, recall = precision_recall_doc_level(retrieved, relevant)

    assert precision == pytest.approx(expected[0])
    assert recall == (None if expected[1] is None else pytest.approx(expected[1]))


def test_all_n_correct_rate_counts_only_queries_right_on_every_attempt() -> None:
    attempts = {"q1": [True, True, True], "q2": [True, False, True], "q3": [False], "q4": [True]}

    assert all_n_correct_rate(attempts) == 0.5
    assert all_n_correct_rate({}) == 0.0


def test_all_n_correct_rate_refuses_a_query_without_attempts() -> None:
    with pytest.raises(ValueError, match="no attempts"):
        all_n_correct_rate({"q1": []})
