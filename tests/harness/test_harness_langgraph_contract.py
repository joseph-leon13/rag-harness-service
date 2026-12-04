"""Canary: the LangGraph facts the harness relies on, checked on the INSTALLED version.

Needs no upstream slice code: tiny throw-away graphs only. If one of these fails after a
langgraph upgrade, the harness design assumptions (BUILD-PLAN section 0) changed.
"""

import operator
from dataclasses import dataclass
from typing import Annotated, TypedDict

import pytest
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt

from tests.fakes import ScriptedChatModel

ANSWER = "alpha beta gamma delta"


@dataclass(frozen=True)
class Ctx:
    tag: str


class CanaryState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    decision: str
    runs: Annotated[list[str], operator.add]


def cfg(thread: str, **extra) -> dict:
    return {"configurable": {"thread_id": thread, **extra}, "recursion_limit": 12}


def build_interrupt_graph(saver, counter: dict):
    """gate (counts executions, then interrupts) -> finish."""

    async def gate(state: CanaryState, runtime: Runtime[Ctx]) -> dict:
        counter["gate"] += 1  # first line: proves the node re-runs from the top on resume
        decision = interrupt({"ask": "approve?", "tag": runtime.context.tag})
        return {"decision": str(decision), "runs": ["gate"]}

    async def finish(state: CanaryState) -> dict:
        return {"runs": ["finish"]}

    graph = StateGraph(CanaryState, context_schema=Ctx)
    graph.add_node("gate", gate)
    graph.add_node("finish", finish)
    graph.add_edge(START, "gate")
    graph.add_edge("gate", "finish")
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=saver)


def build_model_graph(model, *, reuse_model_message: bool, tags: list[str] | None = None):
    bound = model.with_config(tags=tags) if tags else model

    async def synth(state: CanaryState) -> dict:
        response = await bound.ainvoke(state["messages"])
        if reuse_model_message:
            return {"messages": [response]}  # same id as the streamed chunks
        return {"messages": [AIMessage(content=response.content)]}  # NEW id: the duplicate trap

    graph = StateGraph(CanaryState)
    graph.add_node("synthesize", synth)
    graph.add_edge(START, "synthesize")
    graph.add_edge("synthesize", END)
    return graph.compile(checkpointer=InMemorySaver())


async def collect_message_tokens(graph, thread: str) -> list[str]:
    tokens = []
    async for mode, chunk in graph.astream(
        {"messages": [HumanMessage("hi")]},
        cfg(thread),
        stream_mode=["updates", "messages"],
    ):
        if mode == "messages":
            message, metadata = chunk
            assert metadata["langgraph_node"] == "synthesize"
            if isinstance(message, AIMessage) and message.content:
                tokens.append(message.content)
    return tokens


async def test_ainvoke_output_carries_interrupt_with_value():
    counter = {"gate": 0}
    graph = build_interrupt_graph(InMemorySaver(), counter)
    out = await graph.ainvoke({"messages": []}, cfg("t1"), context=Ctx("x"))
    interrupts = out["__interrupt__"]
    assert isinstance(interrupts, tuple | list) and len(interrupts) == 1
    assert interrupts[0].value == {"ask": "approve?", "tag": "x"}
    assert interrupts[0].id


async def test_resume_reruns_node_from_first_line_and_needs_context_again():
    counter = {"gate": 0}
    graph = build_interrupt_graph(InMemorySaver(), counter)
    await graph.ainvoke({"messages": []}, cfg("t1"), context=Ctx("x"))
    snapshot = await graph.aget_state(cfg("t1"))
    assert snapshot.next == ("gate",)
    assert snapshot.created_at is not None

    out = await graph.ainvoke(Command(resume="yes"), cfg("t1"), context=Ctx("x"))
    assert counter["gate"] == 2  # node body re-ran from the top
    assert "__interrupt__" not in out
    assert out["decision"] == "yes"
    assert out["runs"] == ["gate", "finish"]


async def test_context_is_not_checkpointed_so_resume_without_it_has_no_context():
    counter = {"gate": 0}
    graph = build_interrupt_graph(InMemorySaver(), counter)
    await graph.ainvoke({"messages": []}, cfg("t1"), context=Ctx("x"))
    with pytest.raises(AttributeError):  # runtime.context is None when not re-supplied
        await graph.ainvoke(Command(resume="yes"), cfg("t1"))


async def test_astream_list_modes_yield_two_tuples_and_updates_carry_interrupt():
    graph = build_interrupt_graph(InMemorySaver(), {"gate": 0})
    seen = []
    async for item in graph.astream(
        {"messages": []}, cfg("t1"), context=Ctx("x"), stream_mode=["updates", "messages"]
    ):
        assert isinstance(item, tuple) and len(item) == 2
        seen.append(item)
    updates = [chunk for mode, chunk in seen if mode == "updates"]
    interrupt_chunks = [chunk for chunk in updates if "__interrupt__" in chunk]
    assert len(interrupt_chunks) == 1
    assert interrupt_chunks[0]["__interrupt__"][0].value["ask"] == "approve?"


async def test_messages_mode_metadata_names_the_node_and_join_equals_answer():
    model = ScriptedChatModel(responder=lambda _m: ANSWER)
    graph = build_model_graph(model, reuse_model_message=True)
    tokens = await collect_message_tokens(graph, "t1")
    assert "".join(tokens) == ANSWER  # no duplicate emission, no double token (fake-model trap)
    assert len(model.calls) == 1


async def test_new_ai_message_in_node_output_duplicates_the_stream():
    """Documents the trap that the harness avoids by appending the model-returned message."""
    model = ScriptedChatModel(responder=lambda _m: ANSWER)
    graph = build_model_graph(model, reuse_model_message=False)
    tokens = await collect_message_tokens(graph, "t1")
    assert "".join(tokens) == ANSWER + ANSWER


async def test_nostream_tag_suppresses_model_tokens():
    model = ScriptedChatModel(responder=lambda _m: ANSWER)
    graph = build_model_graph(model, reuse_model_message=True, tags=["nostream"])
    tokens = await collect_message_tokens(graph, "t1")
    assert "".join(tokens).count("alpha") <= 1  # at most the node-output emission, never tokens
    assert len(tokens) <= 1


async def test_aupdate_state_as_node_returns_config_with_checkpoint_id_and_forks():
    counter = {"gate": 0}
    graph = build_interrupt_graph(InMemorySaver(), counter)
    await graph.ainvoke({"messages": []}, cfg("t1"), context=Ctx("x"))
    await graph.ainvoke(Command(resume="yes"), cfg("t1"), context=Ctx("x"))
    history = [s async for s in graph.aget_state_history(cfg("t1"))]
    # newest first
    steps = [s.metadata["step"] for s in history]
    assert steps == sorted(steps, reverse=True)
    interrupted = next(s for s in history if s.next == ("gate",) and s.created_at)
    forked_cfg = await graph.aupdate_state(
        interrupted.config, {"decision": "forked"}, as_node="gate"
    )
    assert forked_cfg["configurable"]["checkpoint_id"]
    assert (
        forked_cfg["configurable"]["checkpoint_id"]
        != interrupted.config["configurable"]["checkpoint_id"]
    )
    fork_state = await graph.aget_state(forked_cfg)
    assert fork_state.next == ("finish",)  # continues at the successor of as_node
    out = await graph.ainvoke(None, forked_cfg, context=Ctx("x"))
    assert out["decision"] == "forked"
    assert counter["gate"] == 2  # gate did not run again in the fork


async def test_replay_from_checkpoint_reexecutes_and_interrupt_fires_again():
    graph = build_interrupt_graph(InMemorySaver(), {"gate": 0})
    await graph.ainvoke({"messages": []}, cfg("t1"), context=Ctx("x"))
    await graph.ainvoke(Command(resume="yes"), cfg("t1"), context=Ctx("x"))
    history = [s async for s in graph.aget_state_history(cfg("t1"))]
    interrupted = next(s for s in history if s.next == ("gate",) and s.created_at)
    out = await graph.ainvoke(None, interrupted.config, context=Ctx("x"))
    assert out["__interrupt__"][0].value["ask"] == "approve?"


async def test_empty_thread_and_unknown_checkpoint_snapshots():
    graph = build_interrupt_graph(InMemorySaver(), {"gate": 0})
    empty = await graph.aget_state(cfg("never-used"))
    assert empty.created_at is None and empty.next == ()
    await graph.ainvoke({"messages": []}, cfg("t1"), context=Ctx("x"))
    bogus = await graph.aget_state(cfg("t1", checkpoint_id="no-such-checkpoint"))
    assert bogus.created_at is None


async def test_checkpoint_id_of_another_thread_is_not_visible():
    graph = build_interrupt_graph(InMemorySaver(), {"gate": 0})
    await graph.ainvoke({"messages": []}, cfg("a:t1"), context=Ctx("x"))
    await graph.ainvoke({"messages": []}, cfg("b:t1"), context=Ctx("x"))
    a_head = await graph.aget_state(cfg("a:t1"))
    foreign = await graph.aget_state(
        cfg("b:t1", checkpoint_id=a_head.config["configurable"]["checkpoint_id"])
    )
    assert foreign.created_at is None


async def test_recursion_limit_at_top_level_of_config_raises_graph_recursion_error():
    class LoopState(TypedDict):
        n: int

    async def spin(state: LoopState) -> dict:
        return {"n": state["n"] + 1}

    graph = StateGraph(LoopState)
    graph.add_node("spin", spin)
    graph.add_edge(START, "spin")
    graph.add_conditional_edges("spin", lambda s: "spin", {"spin": "spin"})
    compiled = graph.compile()
    with pytest.raises(GraphRecursionError):
        await compiled.ainvoke({"n": 0}, {"recursion_limit": 4})


async def test_failed_run_then_new_input_on_same_thread_starts_a_fresh_run():
    state = {"fail": True}

    async def flaky(state_in: CanaryState) -> dict:
        if state["fail"]:
            raise RuntimeError("boom")
        return {"runs": ["ok"]}

    graph = StateGraph(CanaryState)
    graph.add_node("flaky", flaky)
    graph.add_edge(START, "flaky")
    graph.add_edge("flaky", END)
    compiled = graph.compile(checkpointer=InMemorySaver())
    with pytest.raises(RuntimeError):
        await compiled.ainvoke({"messages": []}, cfg("t1"))
    state["fail"] = False
    out = await compiled.ainvoke({"messages": []}, cfg("t1"))
    assert out["runs"] == ["ok"]
