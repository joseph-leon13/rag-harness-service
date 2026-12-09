"""Item 3: explicit deterministic edges, no loop on empty retrieval, pure routers, and the
read-path chokepoint (retrieve_chunks)."""

import pytest
from langchain_core.embeddings import Embeddings
from langgraph.graph import END, START

from rag_harness_service.core.exceptions import CircuitOpenError, UpstreamModelError
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.harness.context import (
    APPROVAL_NODE,
    COMPACT_NODE,
    GRAPH_RECURSION_LIMIT,
    RETRIEVE_NODE,
    SYNTHESIZE_NODE,
    thread_config,
)
from rag_harness_service.harness.graph import route_after_approval, route_after_retrieve
from rag_harness_service.harness.retrieval import retrieve_chunks
from rag_harness_service.harness.state import INSUFFICIENT_CONTEXT_ANSWER, new_turn_input
from rag_harness_service.models.domain import TurnStatus
from tests.harness.conftest import HIGH_CONFIDENCE_QUESTION, make_context, make_identity

EXPECTED_EDGES = {
    (START, COMPACT_NODE),
    (COMPACT_NODE, RETRIEVE_NODE),
    (RETRIEVE_NODE, APPROVAL_NODE),
    (RETRIEVE_NODE, SYNTHESIZE_NODE),
    (APPROVAL_NODE, RETRIEVE_NODE),
    (APPROVAL_NODE, SYNTHESIZE_NODE),
    (APPROVAL_NODE, END),
    (SYNTHESIZE_NODE, END),
}


def turn_input(question: str, **kwargs):
    return new_turn_input(turn_id="trace-1", question=question, model_alias="smart", **kwargs)


def router_state(**overrides):
    state = turn_input("q")
    state.update(overrides)
    return state


def test_edge_set_is_exactly_the_specified_graph(stack_factory):
    graph = stack_factory().graph.get_graph()
    assert {(edge.source, edge.target) for edge in graph.edges} == EXPECTED_EDGES
    assert set(graph.nodes) == {
        START,
        COMPACT_NODE,
        RETRIEVE_NODE,
        APPROVAL_NODE,
        SYNTHESIZE_NODE,
        END,
    }


def test_route_after_retrieve_is_pure_on_needs_review():
    assert route_after_retrieve(router_state(needs_review=True)) == APPROVAL_NODE
    assert route_after_retrieve(router_state(needs_review=False)) == SYNTHESIZE_NODE


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"status": TurnStatus.DECLINED.value}, END),
        # declined wins even if the question was edited
        (
            {
                "status": TurnStatus.DECLINED.value,
                "effective_question": "edited",
                "retrieval_attempts": 1,
            },
            END,
        ),
        ({"effective_question": "edited", "retrieval_attempts": 1}, RETRIEVE_NODE),
        # attempts exhausted: never a third retrieval
        ({"effective_question": "edited", "retrieval_attempts": 2}, SYNTHESIZE_NODE),
        ({"effective_question": "q", "retrieval_attempts": 1}, SYNTHESIZE_NODE),
    ],
)
def test_route_after_approval(overrides, expected):
    assert route_after_approval(router_state(**overrides)) == expected


async def test_empty_retrieval_answers_insufficient_context_without_looping_or_llm(stack_factory):
    stack = stack_factory()
    identity = make_identity()
    config = {**thread_config(identity, "t1"), "recursion_limit": 4}
    out = await stack.graph.ainvoke(
        turn_input("anything at all"), config, context=make_context(identity, stack.settings)
    )
    assert "__interrupt__" not in out
    assert out["answer"] == INSUFFICIENT_CONTEXT_ANSWER
    assert out["status"] == TurnStatus.ANSWERED.value
    assert out["retrieval_attempts"] == 1
    assert out["citations_verified"] is True
    assert out["cited_doc_ids"] == [] and out["unknown_citations"] == []
    assert out["execution_modes"] == ["retrieval_empty", "insufficient_context"]
    assert stack.embeddings.query_calls == 1
    assert stack.synth.calls == [] and stack.fast.calls == []


async def test_empty_retrieval_never_requests_review_even_with_hitl_on(stack_factory):
    stack = stack_factory()
    identity = make_identity()
    out = await stack.graph.ainvoke(
        turn_input("nothing indexed"),
        thread_config(identity, "t1"),
        context=make_context(identity, stack.settings, hitl_enabled=True),
    )
    assert "__interrupt__" not in out and out["needs_review"] is False


async def test_grounded_answer_cites_retrieved_doc(stack_factory):
    stack = stack_factory()
    await stack.seed("doc-a")
    identity = make_identity()
    out = await stack.graph.ainvoke(
        turn_input(HIGH_CONFIDENCE_QUESTION),
        thread_config(identity, "t1"),
        context=make_context(identity, stack.settings),
    )
    assert out["status"] == TurnStatus.ANSWERED.value
    assert out["cited_doc_ids"] == ["doc-a"]
    assert out["citations_verified"] is True
    assert out["confidence"] == pytest.approx(1.0)
    assert out["execution_modes"] == ["retrieval", "synthesis"]
    assert out["prompt_version"].startswith("synthesize@")
    assert len(stack.synth.calls) == 1
    assert [type(m).__name__ for m in out["messages"]] == ["HumanMessage", "AIMessage"]


async def test_model_failure_becomes_upstream_error_and_leaves_no_pair(stack_factory):
    stack = stack_factory(synth_fail_with=RuntimeError("provider exploded"))
    await stack.seed("doc-a")
    identity = make_identity()
    config = thread_config(identity, "t1")
    with pytest.raises(UpstreamModelError) as raised:
        await stack.graph.ainvoke(
            turn_input(HIGH_CONFIDENCE_QUESTION),
            config,
            context=make_context(identity, stack.settings),
        )
    assert raised.value.details == {"alias": "smart", "kind": "unknown"}
    assert "provider exploded" not in raised.value.message  # no provider detail leaks
    snapshot = await stack.graph.aget_state(config)
    assert not snapshot.values.get("messages")  # only complete pairs are ever stored


async def test_open_breaker_surfaces_circuit_open_not_upstream_error(stack_factory):
    stack = stack_factory(synth_fail_with=RuntimeError("x"), breaker_failure_threshold=1)
    await stack.seed("doc-a")
    identity = make_identity()
    context = make_context(identity, stack.settings)
    with pytest.raises(UpstreamModelError):
        await stack.graph.ainvoke(
            turn_input(HIGH_CONFIDENCE_QUESTION), thread_config(identity, "t1"), context=context
        )
    with pytest.raises(CircuitOpenError):
        await stack.graph.ainvoke(
            turn_input(HIGH_CONFIDENCE_QUESTION), thread_config(identity, "t2"), context=context
        )
    assert len(stack.synth.calls) == 1  # the open breaker never reached the model


async def test_graph_without_runtime_context_fails_loudly(stack_factory):
    stack = stack_factory()
    identity = make_identity()
    with pytest.raises(Exception) as raised:
        await stack.graph.ainvoke(turn_input("q"), thread_config(identity, "t1"))
    assert "HarnessContext" in str(raised.value)


# ---- retrieve_chunks: the read-path chokepoint ---------------------------------------------


async def test_retrieve_chunks_scopes_tenant_and_clearance_and_redacts(stack_factory):
    stack = stack_factory()
    await stack.seed("mine", "alpha beta contact 4111 1111 1111 1111 or bob@example.com")
    await stack.seed("secret", "alpha beta gamma", classification=Classification.CONFIDENTIAL)
    await stack.seed("theirs", "alpha beta gamma delta", tenant_id="tenant-b")
    chunks = await retrieve_chunks(stack.deps, make_identity(), "alpha beta gamma delta", top_k=5)
    assert [c["doc_id"] for c in chunks] == ["mine"]  # not "secret" (clearance), not "theirs"
    assert "<redacted:card>" in chunks[0]["text"] and "<redacted:email>" in chunks[0]["text"]
    assert "4111" not in chunks[0]["text"] and "bob@example.com" not in chunks[0]["text"]
    assert stack.embeddings.query_calls == 1


async def test_retrieve_chunks_higher_clearance_sees_restricted_docs(stack_factory):
    stack = stack_factory()
    await stack.seed("secret", "alpha beta gamma", classification=Classification.CONFIDENTIAL)
    reader = make_identity(clearance=Classification.CONFIDENTIAL)
    chunks = await retrieve_chunks(stack.deps, reader, "alpha beta gamma", top_k=5)
    assert [c["doc_id"] for c in chunks] == ["secret"]


async def test_retrieve_chunks_respects_top_k_and_orders_by_score(stack_factory):
    stack = stack_factory()
    await stack.seed("far", "alpha one two three")
    await stack.seed("near", "alpha beta gamma delta")
    await stack.seed("mid", "alpha beta two three")
    chunks = await retrieve_chunks(stack.deps, make_identity(), "alpha beta gamma delta", top_k=2)
    assert [c["doc_id"] for c in chunks] == ["near", "mid"]


class ExplodingEmbeddings(Embeddings):
    def embed_documents(self, texts):
        raise RuntimeError("boom")

    def embed_query(self, text):
        raise RuntimeError("boom with secret detail")


async def test_retrieve_chunks_wraps_embedding_failure_and_trips_the_embed_breaker(stack_factory):
    stack = stack_factory(breaker_failure_threshold=1)
    stack.provider._embeddings = ExplodingEmbeddings()
    with pytest.raises(UpstreamModelError) as raised:
        await retrieve_chunks(stack.deps, make_identity(), "q", top_k=3)
    assert "secret detail" not in raised.value.message
    with pytest.raises(CircuitOpenError):
        await retrieve_chunks(stack.deps, make_identity(), "q", top_k=3)


def test_graph_recursion_limit_covers_the_longest_legal_path():
    assert GRAPH_RECURSION_LIMIT >= 5  # compact, retrieve, approval, retrieve, synthesize
