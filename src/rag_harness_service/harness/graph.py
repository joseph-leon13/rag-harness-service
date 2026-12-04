"""The explicit deterministic graph. The edge set is pinned by a test.

START -> compact_history -> retrieve -> (approval | synthesize)
approval -> (retrieve | synthesize | END)        synthesize -> END

Routers are pure functions of state: HITL's `needs_review` is computed in the retrieve node from
the runtime context, so routers never depend on runtime injection.
"""

from typing import Final

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from rag_harness_service.harness.agents import (
    make_approval_node,
    make_compact_node,
    make_retrieve_node,
    make_synthesize_node,
)
from rag_harness_service.harness.context import (
    APPROVAL_NODE,
    COMPACT_NODE,
    RETRIEVE_NODE,
    SYNTHESIZE_NODE,
    HarnessContext,
    HarnessDeps,
)
from rag_harness_service.harness.state import HarnessState
from rag_harness_service.models.domain import TurnStatus

MAX_RETRIEVAL_ATTEMPTS: Final = 2  # the original retrieval + one re-retrieval after an edit


def route_after_retrieve(state: HarnessState) -> str:
    return APPROVAL_NODE if state["needs_review"] else SYNTHESIZE_NODE


def route_after_approval(state: HarnessState) -> str:
    if state["status"] == TurnStatus.DECLINED.value:
        return END
    if (
        state["effective_question"] != state["question"]
        and state["retrieval_attempts"] < MAX_RETRIEVAL_ATTEMPTS
    ):
        return RETRIEVE_NODE
    return SYNTHESIZE_NODE


def build_graph(deps: HarnessDeps, checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
    graph = StateGraph(HarnessState, context_schema=HarnessContext)
    graph.add_node(COMPACT_NODE, make_compact_node(deps))
    graph.add_node(RETRIEVE_NODE, make_retrieve_node(deps))
    graph.add_node(APPROVAL_NODE, make_approval_node())
    graph.add_node(SYNTHESIZE_NODE, make_synthesize_node(deps))

    graph.add_edge(START, COMPACT_NODE)
    graph.add_edge(COMPACT_NODE, RETRIEVE_NODE)
    graph.add_conditional_edges(
        RETRIEVE_NODE,
        route_after_retrieve,
        {APPROVAL_NODE: APPROVAL_NODE, SYNTHESIZE_NODE: SYNTHESIZE_NODE},
    )
    graph.add_conditional_edges(
        APPROVAL_NODE,
        route_after_approval,
        {RETRIEVE_NODE: RETRIEVE_NODE, SYNTHESIZE_NODE: SYNTHESIZE_NODE, END: END},
    )
    graph.add_edge(SYNTHESIZE_NODE, END)
    return graph.compile(checkpointer=checkpointer)
