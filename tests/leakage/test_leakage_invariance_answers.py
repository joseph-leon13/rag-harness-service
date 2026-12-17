"""Twin-world invariance of the answering paths: query, stream and the approval decision.

For the same caller, the messages sent to the chat model (so a leak into the prompt is caught even
when it never reaches the answer), the answer, citations, confidence, modes, diagnostics apart from
timings, the stream events and the approval interrupt must not depend on documents the caller may
not read. Runs the hybrid default and dense-only, with approval enabled so low-confidence turns stop
and are approved."""

import pytest

from tests.harness.conftest import stack_factory  # noqa: F401
from tests.leakage.leakage_harness import (
    ANSWER_MUTANT_CASES,
    DIMENSIONS,
    MUTANTS,
    SCENARIOS,
    build_twins,
    differences,
    observe_answers,
)

LEXICAL = pytest.mark.parametrize("lexical", [True, False], ids=["hybrid", "dense-only"])
DIMENSION = pytest.mark.parametrize("dimension", list(DIMENSIONS.values()), ids=list(DIMENSIONS))
SCENARIO = pytest.mark.parametrize("scenario", SCENARIOS, ids=[s.name for s in SCENARIOS])


@DIMENSION
@SCENARIO
@LEXICAL
async def test_answers_prompts_and_decisions_are_identical_with_and_without_hidden_documents(
    stack_factory,  # noqa: F811
    dimension,
    scenario,
    lexical,
):
    for question in scenario.questions:
        # fresh worlds per question: a thread's history must not carry over between questions
        twins = await build_twins(stack_factory, dimension, scenario, lexical=lexical, hitl=True)
        visible = await observe_answers(twins.visible, question)
        hidden = await observe_answers(twins.hidden, question)

        # positive control: the visible documents reach the chat model, so equality is not vacuous
        assert visible["model_calls"], f"the chat model was never called for {question!r}"
        assert visible["query"].retrieved_doc_ids or visible["query"].interrupt is not None
        prompt_text = " ".join(m[1] for call in hidden["model_calls"] for m in call)
        assert not any(doc.doc_id in prompt_text for doc in scenario.hidden)
        assert differences(visible, hidden) == []


@DIMENSION
async def test_the_approval_decision_is_identical_for_a_low_confidence_turn(
    stack_factory,  # noqa: F811
    dimension,
):
    # the hidden exact match would lift confidence to 1.0 and skip approval if it were counted
    scenario = next(s for s in SCENARIOS if s.name == "best_dense_match_is_hidden")
    question = "quarterly revenue forecast margin projections"
    twins = await build_twins(stack_factory, dimension, scenario, lexical=True, hitl=True)

    visible = await observe_answers(twins.visible, question)
    hidden = await observe_answers(twins.hidden, question)

    assert visible["query"].status == hidden["query"].status
    assert visible["query"].confidence == hidden["query"].confidence
    assert differences(visible, hidden) == []


@pytest.mark.parametrize(("mutant", "dimension_name"), ANSWER_MUTANT_CASES)
async def test_the_harness_detects_a_prompt_or_answer_leak_introduced_by_each_mutant(
    stack_factory,  # noqa: F811
    monkeypatch,
    mutant,
    dimension_name,
):
    dimension = DIMENSIONS[dimension_name]
    detected: list[str] = []
    with MUTANTS[mutant].install(monkeypatch):
        for scenario in SCENARIOS:
            question = scenario.questions[0]
            twins = await build_twins(stack_factory, dimension, scenario, lexical=True, hitl=True)
            visible = await observe_answers(twins.visible, question)
            hidden = await observe_answers(twins.hidden, question)
            if differences(visible, hidden):
                detected.append(scenario.name)

    assert detected, f"mutant {mutant!r} went unnoticed on dimension {dimension.name!r}"
