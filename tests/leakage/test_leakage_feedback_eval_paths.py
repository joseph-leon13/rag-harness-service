"""Twin-world invariance of feedback submission, the review queue (list, approve, reject) and
retrieval-only eval runs. The hidden world also holds a privileged user's answered thread and
correction over the hidden documents."""

import pytest

from tests.harness.conftest import stack_factory  # noqa: F401
from tests.leakage.leakage_harness import (
    DIMENSIONS,
    SCENARIOS,
    build_twins,
    differences,
)
from tests.leakage.leakage_state import STATE_MUTANTS, observe_review, state_cases

LEXICAL = pytest.mark.parametrize("lexical", [True, False], ids=["hybrid", "dense-only"])
DIMENSION = pytest.mark.parametrize("dimension", list(DIMENSIONS.values()), ids=list(DIMENSIONS))
SCENARIO = pytest.mark.parametrize("scenario", SCENARIOS, ids=[s.name for s in SCENARIOS])


@DIMENSION
@SCENARIO
@LEXICAL
async def test_feedback_review_and_eval_runs_are_identical_with_and_without_hidden_documents(
    stack_factory,  # noqa: F811
    dimension,
    scenario,
    lexical,
):
    twins = await build_twins(stack_factory, dimension, scenario, lexical=lexical)

    visible, _ = await observe_review(twins.visible)
    hidden, facts = await observe_review(twins.hidden)

    # positive controls: the hidden candidate is real and built from hidden documents, and the
    # caller's own candidates are listed, decided and evaluated
    hidden_ids = {d.doc_id for d in (*scenario.hidden, *scenario.hidden_raw)}
    assert hidden_ids & set(facts["retrieved"])
    assert facts["candidate"] in facts["listed_for_privileged"]
    assert len(visible["candidates"]) == 2 and len(visible["candidates_limited"]) == 1
    assert visible["approve"]["ok"] and visible["reject"]["ok"]
    assert visible["candidates_after"] == [] and len(visible["eval_examples"]) == 1
    assert visible["eval_run"]["mean_precision"] > 0
    assert visible["review_of_hidden_candidate"]["error"][0] == "FEEDBACK_NOT_FOUND"
    assert visible["feedback_on_another_callers_trace"]["error"][0] == "TRACE_NOT_FOUND"
    assert differences(visible, hidden) == []


# ------------------------------------------------------------------------------------ mutants


async def _differing_parts(stack_factory, dimension_name) -> set[str]:  # noqa: F811
    detected: set[str] = set()
    for scenario in SCENARIOS:
        twins = await build_twins(stack_factory, DIMENSIONS[dimension_name], scenario, lexical=True)
        visible, _ = await observe_review(twins.visible)
        hidden, _ = await observe_review(twins.hidden)
        detected |= {key for key in visible if differences(visible[key], hidden[key])}
    return detected


@pytest.mark.parametrize(
    ("mutant", "dimension_name"), state_cases("review visibility check removed")
)
async def test_the_review_observation_detects_a_removed_visibility_check(
    stack_factory,  # noqa: F811
    monkeypatch,
    mutant,
    dimension_name,
):
    with STATE_MUTANTS[mutant].install(monkeypatch):
        detected = await _differing_parts(stack_factory, dimension_name)

    assert {"candidates", "review_of_hidden_candidate"} <= detected


@pytest.mark.parametrize(("mutant", "dimension_name"), state_cases("every scope widened"))
async def test_the_review_and_eval_observations_detect_a_widened_scope(
    stack_factory,  # noqa: F811
    monkeypatch,
    mutant,
    dimension_name,
):
    with STATE_MUTANTS[mutant].install(monkeypatch):
        detected = await _differing_parts(stack_factory, dimension_name)

    assert {"candidates", "eval_run"} <= detected
