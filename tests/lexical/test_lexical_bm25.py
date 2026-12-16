"""The pure BM25 reference: hand-computed values, so the formula itself is pinned independently of
every backend that is compared against it."""

import math

import pytest

from rag_harness_service.models.domain import LexicalTerm
from rag_harness_service.retrieval.lexical.bm25 import bm25_scores, idf, unique_terms


def term(*members: str) -> LexicalTerm:
    return LexicalTerm(key=min(members), members=tuple(sorted(members)))


def test_idf_has_the_plus_one_so_a_common_term_stays_positive():
    assert idf(10, 10) == pytest.approx(math.log(1 + 0.5 / 10.5))
    assert idf(10, 10) > 0
    assert idf(10, 1) == pytest.approx(math.log(1 + 9.5 / 1.5))


def test_one_term_against_the_textbook_formula():
    chunks = {"a": ({"x": 3}, 10), "b": ({"x": 1, "y": 2}, 2), "c": ({"y": 1}, 6)}
    k1, b = 1.2, 0.75
    average = (10 + 2 + 6) / 3

    scores = bm25_scores([term("x")], chunks, k1=k1, b=b)

    weight = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    assert scores == pytest.approx(
        {
            "a": weight * 3 * (k1 + 1) / (3 + k1 * (1 - b + b * 10 / average)),
            "b": weight * 1 * (k1 + 1) / (1 + k1 * (1 - b + b * 2 / average)),
        },
        rel=1e-12,
    )


def test_a_chunk_matching_no_term_is_absent():
    assert bm25_scores([term("zzz")], {"a": ({"x": 1}, 1)}, k1=1.2, b=0.75) == {}
    assert bm25_scores([], {"a": ({"x": 1}, 1)}, k1=1.2, b=0.75) == {}
    assert bm25_scores([term("x")], {}, k1=1.2, b=0.75) == {}


def test_a_group_sums_tf_and_counts_any_member_once_for_df():
    chunks = {"a": ({"car": 1, "auto": 2}, 3), "b": ({"auto": 1}, 1), "c": ({"bus": 1}, 1)}
    k1, b = 1.2, 0.75
    average = 5 / 3

    scores = bm25_scores([term("auto", "car")], chunks, k1=k1, b=b)

    weight = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))  # df 2: a and b, not 3 member postings
    assert scores["a"] == pytest.approx(
        weight * 3 * (k1 + 1) / (3 + k1 * (1 - b + b * 3 / average)), rel=1e-12
    )
    assert set(scores) == {"a", "b"}


def test_zero_length_chunks_count_toward_n_and_avgdl_but_never_match():
    with_empty = bm25_scores([term("x")], {"a": ({"x": 1}, 1), "e": ({}, 0)}, k1=1.2, b=0.75)
    without = bm25_scores([term("x")], {"a": ({"x": 1}, 1)}, k1=1.2, b=0.75)

    assert set(with_empty) == {"a"}
    assert with_empty["a"] != pytest.approx(without["a"])


def test_terms_are_deduplicated_by_key_and_summed_in_sorted_key_order():
    chunks = {"a": ({"x": 1, "y": 1}, 2), "b": ({"y": 1}, 1)}

    once = bm25_scores([term("x"), term("y")], chunks, k1=1.2, b=0.75)
    twice = bm25_scores([term("y"), term("x"), term("x"), term("y")], chunks, k1=1.2, b=0.75)

    assert once == twice
    assert [t.key for t in unique_terms([term("y"), term("x"), term("y")])] == ["x", "y"]


def test_a_term_in_every_chunk_still_contributes():
    scores = bm25_scores([term("x")], {"a": ({"x": 1}, 1), "b": ({"x": 2}, 2)}, k1=1.2, b=0.75)

    assert all(score > 0 for score in scores.values())
