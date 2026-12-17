"""Reciprocal rank fusion, the permission filter and the diversity filter, on hand-built
candidates."""

import pytest

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import ChunkRecord
from rag_harness_service.retrieval.config import RetrievalConfig
from rag_harness_service.retrieval.contracts import Candidate, RetrievalRequest
from rag_harness_service.retrieval.stages.diversity import DiversityFilter
from rag_harness_service.retrieval.stages.filtering import PermissionFilter
from rag_harness_service.retrieval.stages.fusion import RrfFuser
from tests.authzhelpers import scope_allowing


def candidate(
    chunk_id: str,
    leg: str,
    rank: int,
    *,
    doc: str | None = None,
    text: str | None = None,
    embedding=(1.0, 0.0),
    dense: float = 0.5,
    tenant: str = "t",
    classification: Classification = Classification.PUBLIC,
) -> Candidate:
    chunk = ChunkRecord(
        tenant_id=tenant,
        doc_id=doc or chunk_id.split("#")[0],
        chunk_id=chunk_id,
        text=text or f"text of {chunk_id}",
        embedding=tuple(embedding),
        classification=classification,
        embedding_model="m",
    )
    return Candidate(
        chunk=chunk, dense_score=dense, leg_ranks={leg: rank}, leg_scores={leg: float(10 - rank)}
    )


def ids(candidates) -> list[str]:
    return [c.chunk.chunk_id for c in candidates]


def test_one_leg_passes_through_unchanged_with_no_fused_score():
    legs = {"dense": [candidate("b#0", "dense", 1), candidate("a#0", "dense", 2)]}

    fused = RrfFuser().fuse(legs, rrf_k=60)

    assert ids(fused) == ["b#0", "a#0"]
    assert all(c.fused_score is None for c in fused)


def test_rrf_scores_and_order_match_a_hand_computation():
    a, b, c, d = ("a#0", "b#0", "c#0", "d#0")
    legs = {
        "dense": [candidate(a, "dense", 1), candidate(b, "dense", 2), candidate(c, "dense", 3)],
        "lexical": [
            candidate(c, "lexical", 1),
            candidate(a, "lexical", 2),
            candidate(d, "lexical", 3),
        ],
    }

    fused = RrfFuser().fuse(legs, rrf_k=60)

    # a: 1/61 + 1/62, c: 1/63 + 1/61, b: 1/62, d: 1/63
    assert ids(fused) == [a, c, b, d]
    by_id = {x.chunk.chunk_id: x for x in fused}
    assert by_id[a].fused_score == pytest.approx(1 / 61 + 1 / 62)
    assert by_id[c].fused_score == pytest.approx(1 / 63 + 1 / 61)
    assert by_id[b].fused_score == pytest.approx(1 / 62)
    assert by_id[d].fused_score == pytest.approx(1 / 63)
    assert dict(by_id[a].leg_ranks) == {"dense": 1, "lexical": 2}
    assert dict(by_id[d].leg_ranks) == {"lexical": 3}


def test_the_rrf_constant_changes_the_scores():
    legs = {"dense": [candidate("a#0", "dense", 1)], "lexical": [candidate("a#0", "lexical", 1)]}

    fused = RrfFuser().fuse(legs, rrf_k=10)

    assert fused[0].fused_score == pytest.approx(2 / 11)


def test_exact_ties_break_by_chunk_id_not_by_leg_order():
    legs = {
        "dense": [candidate("b#0", "dense", 1), candidate("a#0", "dense", 2)],
        "lexical": [candidate("a#0", "lexical", 1), candidate("b#0", "lexical", 2)],
    }

    fused = RrfFuser().fuse(legs, rrf_k=60)

    assert fused[0].fused_score == fused[1].fused_score
    assert ids(fused) == ["a#0", "b#0"]


def test_three_legs_sum_every_contribution():
    legs = {
        "dense": [candidate("a#0", "dense", 1)],
        "lexical": [candidate("a#0", "lexical", 4)],
        "identifier": [candidate("a#0", "identifier", 2)],
    }

    fused = RrfFuser().fuse(legs, rrf_k=60)

    assert fused[0].fused_score == pytest.approx(1 / 61 + 1 / 64 + 1 / 62)
    assert dict(fused[0].leg_ranks) == {"dense": 1, "lexical": 4, "identifier": 2}


# ---- the permission filter ----------------------------------------------------------------------


def request(config: RetrievalConfig | None = None) -> RetrievalRequest:
    return RetrievalRequest(
        tenant_id="t",
        scope=scope_allowing("t", frozenset({Classification.PUBLIC})),
        question="q",
        top_k=5,
        config=config or RetrievalConfig(),
    )


def test_the_permission_filter_drops_each_kind_of_violation_and_counts_it():
    kept = candidate("ok#0", "dense", 1)
    foreign = candidate("f#0", "dense", 2, tenant="other")
    above = candidate("s#0", "dense", 3, classification=Classification.RESTRICTED)

    result = PermissionFilter().apply(request(), [foreign, kept, above])

    assert ids(result.kept) == ["ok#0"]
    assert dict(result.dropped) == {"tenant": 1, "classification": 1}


def test_the_permission_filter_reports_nothing_when_nothing_is_wrong():
    result = PermissionFilter().apply(request(), [candidate("ok#0", "dense", 1)])

    assert dict(result.dropped) == {} and ids(result.kept) == ["ok#0"]


# ---- diversity ----------------------------------------------------------------------------------


def test_exact_normalized_duplicates_keep_the_first():
    same = [
        candidate("a#0", "dense", 1, text="The  Same\ntext"),
        candidate("b#0", "dense", 2, text="the same text"),
        candidate("c#0", "dense", 3, text="different"),
    ]

    result = DiversityFilter().apply(request(RetrievalConfig(max_chunks_per_doc=9)), same)

    assert ids(result.kept) == ["a#0", "c#0"]
    assert dict(result.dropped) == {"duplicate": 1}


def test_near_duplicates_above_the_cosine_threshold_are_dropped():
    cands = [
        candidate("a#0", "dense", 1, embedding=(1.0, 0.0)),
        candidate("b#0", "dense", 2, embedding=(0.99, 0.01)),
        candidate("c#0", "dense", 3, embedding=(0.0, 1.0)),
    ]

    result = DiversityFilter().apply(request(RetrievalConfig(near_duplicate_cosine=0.95)), cands)

    assert ids(result.kept) == ["a#0", "c#0"]
    assert dict(result.dropped) == {"near_duplicate": 1}


def test_the_per_document_cap_keeps_the_best_chunks_of_each_document():
    cands = [candidate(f"d1#{i}", "dense", i + 1, doc="d1") for i in range(3)]
    cands.append(candidate("d2#0", "dense", 4, doc="d2"))

    result = DiversityFilter().apply(request(RetrievalConfig(max_chunks_per_doc=2)), cands)

    assert ids(result.kept) == ["d1#0", "d1#1", "d2#0"]
    assert dict(result.dropped) == {"per_document": 1}


def test_mmr_promotes_a_different_chunk_over_a_redundant_one():
    cands = [
        candidate("a#0", "dense", 1, embedding=(1.0, 0.0), dense=0.9),
        candidate("b#0", "dense", 2, embedding=(0.9, 0.1), dense=0.85),
        candidate("c#0", "dense", 3, embedding=(0.0, 1.0), dense=0.5),
    ]

    relevance_only = DiversityFilter().apply(request(RetrievalConfig(mmr_lambda=1.0)), cands)
    diverse = DiversityFilter().apply(request(RetrievalConfig(mmr_lambda=0.3)), cands)

    assert ids(relevance_only.kept) == ["a#0", "b#0", "c#0"]
    assert ids(diverse.kept) == ["a#0", "c#0", "b#0"]
