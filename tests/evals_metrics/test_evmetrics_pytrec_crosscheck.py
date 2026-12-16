"""Our ranking metrics against trec_eval itself (`pytrec_eval`, a DEV-only dependency).

Compared to 1e-9: ndcg@10 (`ndcg_cut_10`), MAP cut at 100 (`map_cut_100`), MRR@10 (`recip_rank` on
the run truncated to its first 10 documents) and recall@100 (`recall_100`), P@10 (`P_10`).
trec_eval ranks by score and breaks ties by document id, so every run here has DISTINCT scores
that follow the ranking. Queries without a relevant judgment are skipped: trec_eval reports 0 for
them where this project reports "undefined" (and excludes them), by design (see ranking.py).
"""

import json
import random
from pathlib import Path

import pytest
import pytrec_eval

from rag_harness_service.evals.metrics.ranking import (
    average_precision,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

TOLERANCE = 1e-9
EXPECTED = json.loads((Path(__file__).parent / "EXPECTED_METRICS.json").read_text("utf-8"))
MEASURES = {"ndcg_cut_10", "map_cut_100", "recip_rank", "recall_100", "P_10"}
JSON_KEYS = {  # pytrec measure -> key in EXPECTED_METRICS.json
    "ndcg_cut_10": "ndcg@10",
    "map_cut_100": "map@100",
    "recip_rank": "mrr@10",
    "recall_100": "recall@100",
    "P_10": "precision@10",
}


def ours(ranking: list[str], qrels: dict[str, int]) -> dict[str, float | None]:
    return {
        "ndcg_cut_10": ndcg_at_k(ranking, qrels, 10),
        "map_cut_100": average_precision(ranking, qrels, 100),
        "recip_rank": reciprocal_rank(ranking, qrels, 10),
        "recall_100": recall_at_k(ranking, qrels, 100),
        "P_10": precision_at_k(ranking, qrels, 10),
    }


def trec(ranking: list[str], qrels: dict[str, int]) -> dict[str, float]:
    """trec_eval's value of each measure. MRR@10 is the run cut to 10 documents: `recip_rank` has
    no cutoff of its own."""
    assert len(set(ranking)) == len(ranking), "a run holds each document once"
    size = len(ranking)

    def run_of(docs: list[str]) -> dict[str, dict[str, float]]:
        # distinct, strictly decreasing scores (the jitter is smaller than the gap of 1)
        return {
            "q": {doc: (size - i) + 0.25 * ((i * 7919) % 13) / 13 for i, doc in enumerate(docs)}
        }

    evaluator = pytrec_eval.RelevanceEvaluator({"q": dict(qrels)}, MEASURES)
    full = evaluator.evaluate(run_of(ranking))["q"]
    cut = evaluator.evaluate(run_of(ranking[:10]))["q"]
    return {**full, "recip_rank": cut["recip_rank"]}


def has_relevant(qrels: dict[str, int]) -> bool:
    return any(rel >= 1 for rel in qrels.values())


def assert_agree(ranking: list[str], qrels: dict[str, int], label: str) -> None:
    expected = trec(ranking, qrels)
    actual = ours(ranking, qrels)
    for measure in sorted(MEASURES):
        assert actual[measure] is not None, f"{label}: {measure} undefined"
        assert actual[measure] == pytest.approx(expected[measure], abs=TOLERANCE), (
            f"{label}: {measure} ours={actual[measure]!r} trec_eval={expected[measure]!r}"
        )


def random_case(rng: random.Random) -> tuple[list[str], dict[str, int]]:
    pool = [f"d{n:03d}" for n in range(160)]
    judged = rng.sample(pool, rng.randint(1, 40))
    qrels = {doc: rng.choice([0, 0, 1, 1, 2, 3]) for doc in judged}
    qrels[judged[0]] = rng.randint(1, 3)  # at least one relevant document
    length = rng.choice([3, 8, 10, 11, 25, 99, 100, 101, 130])
    ranking = rng.sample(pool, length)
    for doc in rng.sample(judged, min(len(judged), rng.randint(0, 6))):
        if doc not in ranking:  # put some judged documents into the run
            ranking[rng.randrange(len(ranking))] = doc
    ranking = list(dict.fromkeys(ranking))
    return ranking, qrels


def test_the_hand_computed_cases_agree_with_trec_eval():
    checked = 0
    for case in EXPECTED["cases"]:
        qrels = case["qrels"]
        if not has_relevant(qrels):
            continue
        assert_agree(case["ranking"], qrels, case["name"])
        reference = trec(case["ranking"], qrels)  # and the hand-computed file agrees too
        for measure, key in JSON_KEYS.items():
            assert case["expected"][key] == pytest.approx(reference[measure], abs=TOLERANCE), (
                f"{case['name']}: {key} in EXPECTED_METRICS.json vs trec_eval {measure}"
            )
        checked += 1
    assert checked >= 3


def test_200_seeded_random_runs_with_graded_qrels_agree_with_trec_eval():
    rng = random.Random(20260101)
    longest = 0
    for index in range(200):
        ranking, qrels = random_case(rng)
        longest = max(longest, len(ranking))
        assert_agree(ranking, qrels, f"random-{index}")
    assert longest > 100  # the cut at 100 is exercised


def test_the_comparison_notices_a_wrong_value():
    ranking, qrels = ["a", "b", "c"], {"c": 2, "x": 1}

    wrong = {**ours(ranking, qrels), "P_10": 0.5}

    assert wrong["P_10"] != pytest.approx(trec(ranking, qrels)["P_10"], abs=TOLERANCE)
