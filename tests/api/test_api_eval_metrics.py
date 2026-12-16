"""Retrieval-only metrics: pure, no LLM, no app."""

import pytest

from rag_harness_service.evals.metrics.ranking import (
    precision_recall_doc_level as retrieval_precision_recall,
)


@pytest.mark.parametrize(
    ("retrieved", "relevant", "precision", "recall"),
    [
        (["a", "b"], ["a", "b"], 1.0, 1.0),
        (["a", "b", "c", "d"], ["a", "c"], 0.5, 1.0),
        (["a", "x"], ["a", "b", "c", "d"], 0.5, 0.25),
        (["x", "y"], ["a"], 0.0, 0.0),
        ([], ["a", "b"], 0.0, 0.0),
        (["a"], [], 0.0, None),
        ([], [], 0.0, None),
    ],
)
def test_precision_recall_table(
    retrieved: list[str], relevant: list[str], precision: float, recall: float | None
) -> None:
    assert retrieval_precision_recall(retrieved, relevant) == (precision, recall)


def test_retrieved_duplicates_count_once() -> None:
    # three chunks of doc "a" and one of "x": 1 relevant hit over 2 distinct documents
    assert retrieval_precision_recall(["a", "a", "a", "x"], ["a"]) == (0.5, 1.0)


def test_relevant_duplicates_count_once() -> None:
    assert retrieval_precision_recall(["a"], ["a", "a", "b"]) == (1.0, 0.5)


def test_order_does_not_change_the_metrics() -> None:
    assert retrieval_precision_recall(["b", "a"], ["a"]) == retrieval_precision_recall(
        ["a", "b"], ["a"]
    )


def test_empty_retrieval_with_ground_truth_is_zero_recall_not_none() -> None:
    precision, recall = retrieval_precision_recall([], ["a"])
    assert (precision, recall) == (0.0, 0.0)


def test_no_ground_truth_never_reports_a_recall_number() -> None:
    assert retrieval_precision_recall(["a", "b"], [])[1] is None


def test_accepts_any_iterable_and_does_not_consume_twice() -> None:
    assert retrieval_precision_recall((x for x in ["a", "b"]), iter(["a"])) == (0.5, 1.0)
