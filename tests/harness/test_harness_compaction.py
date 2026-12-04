"""Item 15: compaction summarises old turns with the fast model but never splits a human/AI pair."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from rag_harness_service.core.flags import FlagName
from rag_harness_service.harness.memory.compaction import (
    count_units,
    split_for_compaction,
    summarize_messages,
)
from rag_harness_service.harness.prompting import build_compaction_messages
from rag_harness_service.schemas.rag import QueryRequest
from tests.harness.conftest import DOC_TEXT, HIGH_CONFIDENCE_QUESTION, make_identity


def human(text: str) -> HumanMessage:
    return HumanMessage(content=text)


def ai(text: str) -> AIMessage:
    return AIMessage(content=text)


def pairs(n: int, start: int = 0):
    out = []
    for i in range(start, start + n):
        out += [human(f"q{i}"), ai(f"a{i}")]
    return out


def texts(messages) -> list[str]:
    return [m.content for m in messages]


def assert_pair_safe(to_keep):
    if not to_keep:
        return
    assert isinstance(to_keep[0], HumanMessage)
    for index, message in enumerate(to_keep):
        if isinstance(message, AIMessage):
            assert isinstance(to_keep[index - 1], HumanMessage)  # every AI keeps its human


@pytest.mark.parametrize(
    ("messages", "keep", "summarized", "kept"),
    [
        # plenty of pairs: the oldest are summarised, the newest `keep` stay whole
        (pairs(5), 2, ["q0", "a0", "q1", "a1", "q2", "a2"], ["q3", "a3", "q4", "a4"]),
        # fewer pairs than keep: nothing to summarise
        (pairs(2), 4, [], ["q0", "a0", "q1", "a1"]),
        # exactly keep pairs
        (pairs(3), 3, [], ["q0", "a0", "q1", "a1", "q2", "a2"]),
        # orphan leading AI can never be kept (to_keep[0] must be a human)
        ([ai("orphan")] + pairs(2), 4, ["orphan"], ["q0", "a0", "q1", "a1"]),
        (
            [ai("orphan"), ai("orphan2")] + pairs(3),
            2,
            ["orphan", "orphan2", "q0", "a0"],
            ["q1", "a1", "q2", "a2"],
        ),
        # a trailing human without an answer counts as a unit and stays with the newest turns
        (pairs(3) + [human("pending")], 2, ["q0", "a0", "q1", "a1"], ["q2", "a2", "pending"]),
        (pairs(1) + [human("pending")], 2, [], ["q0", "a0", "pending"]),
        # a human with several AI replies keeps all of them together
        (
            [human("q0"), ai("a0"), ai("a0b"), human("q1"), ai("a1")],
            1,
            ["q0", "a0", "a0b"],
            ["q1", "a1"],
        ),
        # two humans in a row: the unanswered one is its own unit
        ([human("q0"), human("q1"), ai("a1")], 1, ["q0"], ["q1", "a1"]),
        # only AI messages
        ([ai("x"), ai("y")], 2, ["x", "y"], []),
        ([], 4, [], []),
    ],
)
def test_split_for_compaction_table(messages, keep, summarized, kept):
    to_summarize, to_keep = split_for_compaction(messages, keep)
    assert texts(to_summarize) == summarized
    assert texts(to_keep) == kept
    assert_pair_safe(to_keep)
    assert len(to_summarize) + len(to_keep) == len(messages)  # nothing lost or duplicated


def test_split_is_pair_safe_for_every_cut_of_a_long_history():
    messages = [ai("orphan")] + pairs(9) + [human("pending")]
    for keep in range(1, 12):
        to_summarize, to_keep = split_for_compaction(messages, keep)
        assert_pair_safe(to_keep)
        assert to_summarize + to_keep == messages


def test_split_rejects_a_keep_below_one():
    with pytest.raises(ValueError):
        split_for_compaction(pairs(3), 0)


def test_count_units():
    assert count_units([]) == 0
    assert count_units(pairs(3)) == 3
    assert count_units([ai("orphan")] + pairs(2) + [human("pending")]) == 3


async def test_summarize_includes_previous_summary_and_roles(stack_factory):
    stack = stack_factory(fast_responder=lambda _m: "  merged summary  ")
    summary = await summarize_messages(
        stack.fast, previous_summary="earlier facts", to_summarize=pairs(1)
    )
    assert summary == "merged summary"
    prompt = stack.fast.calls[0]
    body = prompt[-1].content
    assert "earlier facts" in body and "User: q0" in body and "Assistant: a0" in body


def test_compaction_prompt_marks_missing_previous_summary():
    messages = build_compaction_messages(previous_summary=None, to_summarize=pairs(1))
    assert "(none)" in messages[-1].content


# ---- the node, through the real graph -------------------------------------------------------


async def query(stack, thread="t1", question=HIGH_CONFIDENCE_QUESTION):
    return await stack.service.query(
        make_identity(), QueryRequest(question=question, thread_id=thread)
    )


async def test_nine_pairs_with_trigger_eight_keep_four_summarise_the_oldest_five(stack_factory):
    stack = stack_factory(compaction_trigger_pairs=8, compaction_keep_pairs=4)
    await stack.seed("doc-a", DOC_TEXT)
    identity = make_identity()
    await stack.seed_pairs(identity, "t1", 9)

    response = await query(stack)

    values = (await stack.graph.aget_state(stack.config(identity, "t1"))).values
    assert values["summary"] == "rolling summary of old turns"
    # 4 old pairs kept + the new pair; old pairs 0-4 were summarised away
    assert texts(values["messages"][:8]) == [
        t for i in range(5, 9) for t in (f"old question {i}", f"old answer {i}")
    ]
    assert len(values["messages"]) == 10
    assert_pair_safe(values["messages"])
    assert ("fast", 0.0) in stack.provider.requested
    assert len(stack.fast.calls) == 1
    summarised_text = stack.fast.calls[0][-1].content
    assert "old question 0" in summarised_text and "old answer 4" in summarised_text
    assert "old question 5" not in summarised_text
    assert "history_compacted" in response.execution_modes


async def test_summary_is_injected_once_into_the_system_message(stack_factory):
    stack = stack_factory()
    await stack.seed("doc-a", DOC_TEXT)
    identity = make_identity()
    await stack.seed_pairs(identity, "t1", 9)
    await query(stack)
    prompt = stack.synth.calls[0]
    assert type(prompt[0]).__name__ == "SystemMessage"
    assert "rolling summary of old turns" in prompt[0].content
    assert sum("rolling summary" in str(m.content) for m in prompt) == 1
    kinds = [type(m).__name__ for m in prompt]
    assert kinds == ["SystemMessage"] + ["HumanMessage", "AIMessage"] * 4 + ["HumanMessage"]


async def test_second_compaction_folds_in_the_previous_summary(stack_factory):
    stack = stack_factory(compaction_trigger_pairs=3, compaction_keep_pairs=2)
    await stack.seed("doc-a", DOC_TEXT)
    identity = make_identity()
    await stack.seed_pairs(identity, "t1", 3)
    await query(stack)  # compacts 1 pair, keeps 2 (+ the new pair = 3 pairs)
    await query(stack, question=HIGH_CONFIDENCE_QUESTION)  # 3 pairs again: compacts again
    assert len(stack.fast.calls) == 2
    assert "rolling summary of old turns" in stack.fast.calls[1][-1].content  # previous summary


async def test_below_trigger_makes_no_model_call(stack_factory):
    stack = stack_factory(compaction_trigger_pairs=8, compaction_keep_pairs=4)
    await stack.seed("doc-a", DOC_TEXT)
    identity = make_identity()
    await stack.seed_pairs(identity, "t1", 7)
    response = await query(stack)
    assert stack.fast.calls == []
    assert "history_compacted" not in response.execution_modes
    values = (await stack.graph.aget_state(stack.config(identity, "t1"))).values
    assert len(values["messages"]) == 16 and "summary" not in values


async def test_compaction_flag_off_leaves_history_untouched(stack_factory):
    stack = stack_factory()
    await stack.seed("doc-a", DOC_TEXT)
    identity = make_identity()
    await stack.seed_pairs(identity, "t1", 9)
    await stack.disable_flag(FlagName.HISTORY_COMPACTION)
    await query(stack)
    assert stack.fast.calls == []
    values = (await stack.graph.aget_state(stack.config(identity, "t1"))).values
    assert len(values["messages"]) == 20 and "summary" not in values


async def test_compaction_failure_is_skipped_and_the_turn_still_answers(stack_factory):
    stack = stack_factory(fast_fail_with=RuntimeError("fast model down"))
    await stack.seed("doc-a", DOC_TEXT)
    identity = make_identity()
    await stack.seed_pairs(identity, "t1", 9)
    response = await query(stack)
    assert response.answer and response.status.value == "answered"
    assert "history_compacted" not in response.execution_modes
    values = (await stack.graph.aget_state(stack.config(identity, "t1"))).values
    assert len(values["messages"]) == 20 and "summary" not in values  # nothing was dropped


async def test_empty_summary_is_not_applied(stack_factory):
    stack = stack_factory(fast_responder=lambda _m: "   ")
    await stack.seed("doc-a", DOC_TEXT)
    identity = make_identity()
    await stack.seed_pairs(identity, "t1", 9)
    await query(stack)
    values = (await stack.graph.aget_state(stack.config(identity, "t1"))).values
    assert len(values["messages"]) == 20 and "summary" not in values


async def test_open_fast_breaker_skips_compaction_without_failing_the_turn(stack_factory):
    stack = stack_factory(fast_fail_with=RuntimeError("down"), breaker_failure_threshold=1)
    await stack.seed("doc-a", DOC_TEXT)
    identity = make_identity()
    await stack.seed_pairs(identity, "t1", 9)
    await query(stack)  # trips the fast breaker (failure 1), turn answers
    await query(stack, question=HIGH_CONFIDENCE_QUESTION)  # breaker open: skipped, still answers
    assert len(stack.fast.calls) == 1
    assert len(stack.synth.calls) == 2
