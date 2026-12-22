"""Twin-world invariance of multi-turn threads: second queries, streams, approval resume, rewind
(replay and fork) and the checkpoint listing, including the exact chat-model messages. Also: a
source that moves out of the caller's reach is indistinguishable from a deleted one."""

import pytest

from tests.harness.conftest import stack_factory  # noqa: F401
from tests.leakage.leakage_harness import (
    DIMENSIONS,
    SCENARIOS,
    build_twins,
    differences,
)
from tests.leakage.leakage_state import (
    COMPACTION,
    STATE_MUTANTS,
    SUMMARY_PREFIX,
    canonical,
    observe_compaction,
    observe_conversation,
    stale_thread_problems,
    state_cases,
    summarize_what_it_is_given,
)

LEXICAL = pytest.mark.parametrize("lexical", [True, False], ids=["hybrid", "dense-only"])
DIMENSION = pytest.mark.parametrize("dimension", list(DIMENSIONS.values()), ids=list(DIMENSIONS))
SCENARIO = pytest.mark.parametrize("scenario", SCENARIOS, ids=[s.name for s in SCENARIOS])
ANSWERING_STEPS = ("first", "second", "stream", "replay", "fork")
# every step that must notice a widened scope: the above plus the two approval resumes
RETRIEVING_STEPS = (*ANSWERING_STEPS, "low_approved", "edited_approved")


def _model_calls(observed, label):
    """The chat-model calls of a step, made after approval when the step stopped there."""
    return observed[label]["model_calls"] or observed[f"{label}_approved"]["model_calls"]


@DIMENSION
@SCENARIO
@LEXICAL
async def test_a_multi_turn_thread_is_identical_with_and_without_hidden_documents(
    stack_factory,  # noqa: F811
    dimension,
    scenario,
    lexical,
):
    twins = await build_twins(stack_factory, dimension, scenario, lexical=lexical, hitl=True)

    visible = await observe_conversation(twins.visible)
    hidden = await observe_conversation(twins.hidden)

    # positive controls: every verb ran, reached the chat model and carried history
    assert [label for label, step in visible.items() if "error" in step] == []
    assert visible["low"]["ok"]["interrupt"] is not None  # so resume is exercised
    for label in RETRIEVING_STEPS:
        assert _model_calls(visible, label), f"{label} never reached the chat model"
    edited = visible["edited_approved"]["ok"]
    assert "hitl_edited_question" in edited["execution_modes"] and edited["retrieved_doc_ids"]
    assert visible["declined_resume"]["ok"]["status"] == "declined"
    assert visible["declined_resume"]["model_calls"] == []
    assert len(_model_calls(visible, "second")[0]) > len(_model_calls(visible, "first")[0])
    assert len(visible["listing_after"]["ok"]["checkpoints"]) > len(
        visible["listing"]["ok"]["checkpoints"]
    )
    assert differences(visible, hidden) == []


@DIMENSION
async def test_compaction_and_its_summary_are_identical_with_and_without_hidden_documents(
    stack_factory,  # noqa: F811
    dimension,
):
    scenario = next(s for s in SCENARIOS if s.name == "hidden_text_would_dominate_fusion")
    twins = await build_twins(
        stack_factory,
        dimension,
        scenario,
        lexical=True,
        fast_responder=summarize_what_it_is_given,
        **COMPACTION,
    )

    visible = await observe_compaction(twins.visible)
    hidden = await observe_compaction(twins.hidden)

    # positive controls: the fast model summarised, and a later prompt carries the summary
    assert visible["fast_model_calls"]
    system_prompt = visible["model_calls"][-1][0][1]
    assert SUMMARY_PREFIX in system_prompt
    assert differences(visible, hidden) == []


@DIMENSION
async def test_a_thread_whose_source_became_hidden_is_refused_like_one_whose_source_was_deleted(
    stack_factory,  # noqa: F811
    dimension,
):
    assert await stale_thread_problems(stack_factory, dimension) == []


def test_aliasing_generated_ids_keeps_the_links_between_them():
    def listing(*pairs):
        return canonical([{"checkpoint_id": c, "parent_checkpoint_id": p} for c, p in pairs])

    assert differences(listing(("a", None), ("b", "a")), listing(("x", None), ("y", "x"))) == []
    assert differences(listing(("a", None), ("b", "a")), listing(("x", None), ("y", "z"))) != []

    def traces(*ids):
        return canonical([{"trace_id": i} for i in ids])

    assert differences(traces("a", "b", "a"), traces("x", "y", "x")) == []
    assert differences(traces("a", "b", "a"), traces("x", "y", "y")) != []


# ------------------------------------------------------------------------------------ mutants


@pytest.mark.parametrize(("mutant", "dimension_name"), state_cases("continuation gate removed"))
async def test_the_stale_thread_check_detects_a_removed_continuation_gate(
    stack_factory,  # noqa: F811
    monkeypatch,
    mutant,
    dimension_name,
):
    with STATE_MUTANTS[mutant].install(monkeypatch):
        problems = await stale_thread_problems(stack_factory, DIMENSIONS[dimension_name])

    assert {line.split(":")[0] for line in problems} == {
        "query",
        "stream",
        "resume",
        "replay",
        "fork",
    }


@pytest.mark.parametrize(("mutant", "dimension_name"), state_cases("every scope widened"))
async def test_the_conversation_observation_detects_a_widened_scope_on_each_verb(
    stack_factory,  # noqa: F811
    monkeypatch,
    mutant,
    dimension_name,
):
    detected: set[str] = set()
    with STATE_MUTANTS[mutant].install(monkeypatch):
        for scenario in SCENARIOS:
            twins = await build_twins(
                stack_factory, DIMENSIONS[dimension_name], scenario, lexical=True, hitl=True
            )
            visible = await observe_conversation(twins.visible)
            hidden = await observe_conversation(twins.hidden)
            detected |= {
                label
                for label in visible.keys() & hidden.keys()
                if differences(visible[label], hidden[label])
            }

    assert set(RETRIEVING_STEPS) <= detected, f"unnoticed: {set(RETRIEVING_STEPS) - detected}"


@pytest.mark.parametrize(("mutant", "dimension_name"), state_cases("re-retrieval widens scope"))
async def test_the_conversation_observation_detects_a_widened_re_retrieval(
    stack_factory,  # noqa: F811
    monkeypatch,
    mutant,
    dimension_name,
):
    detected: set[str] = set()
    with STATE_MUTANTS[mutant].install(monkeypatch):
        for scenario in SCENARIOS:
            twins = await build_twins(
                stack_factory, DIMENSIONS[dimension_name], scenario, lexical=True, hitl=True
            )
            visible = await observe_conversation(twins.visible)
            hidden = await observe_conversation(twins.hidden)
            for label in ("first", "second", "low_approved", "stream"):  # before the edit
                assert differences(visible[label], hidden[label]) == [], label
            detected |= {
                label
                for label in visible.keys() & hidden.keys()
                if differences(visible[label], hidden[label])
            }

    assert "edited_approved" in detected
