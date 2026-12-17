"""The streaming producer task (services/rag.py `_astream`): it owns the whole graph iteration
so the trace scope never straddles a `yield`. Pinned here: a dead producer cannot hang the
consumer, the queue is bounded (backpressure), and abandoning the stream awaits its end.
"""

import asyncio

import pytest

from rag_harness_service.core.exceptions import ServiceError
from tests.harness.conftest import make_identity


class ScriptedGraph:
    """Only `astream` is used by `_astream`."""

    def __init__(self, items=(), then=None):
        self.items = list(items)
        self.then = then
        self.produced = 0

    async def astream(self, *args, **kwargs):
        for item in self.items:
            self.produced += 1
            yield item
        if self.then is not None:
            raise self.then


async def stream(stack, graph):
    stack.service._graph = graph
    identity = make_identity()
    grant = await stack.service._authorize_continuation(identity, "t", None)
    return stack.service._astream(
        None, {}, identity, grant=grant, thread_id="t", trace_id="trace-1"
    )


async def test_items_then_end_are_delivered_in_order(stack_factory):
    agen = await stream(stack_factory(), ScriptedGraph([("updates", 1), ("updates", 2)]))

    assert [item async for item in agen] == [("updates", 1), ("updates", 2)]


async def test_a_graph_error_reaches_the_consumer_as_that_error(stack_factory):
    agen = await stream(stack_factory(), ScriptedGraph([("updates", 1)], then=ValueError("boom")))

    assert await anext(agen) == ("updates", 1)
    with pytest.raises(ValueError, match="boom"):
        await anext(agen)


async def test_a_cancelled_producer_ends_the_stream_instead_of_hanging_the_consumer(
    stack_factory,
):
    agen = await stream(
        stack_factory(), ScriptedGraph([("updates", 1)], then=asyncio.CancelledError())
    )

    assert await anext(agen) == ("updates", 1)
    with pytest.raises(ServiceError, match="ended unexpectedly"):
        await asyncio.wait_for(anext(agen), 2)  # a hang would time out here


async def test_a_producer_cancelled_before_its_first_item_does_not_hang_either(stack_factory):
    agen = await stream(stack_factory(), ScriptedGraph([], then=asyncio.CancelledError()))

    with pytest.raises(ServiceError, match="ended unexpectedly"):
        await asyncio.wait_for(anext(agen), 2)


async def test_the_producer_cannot_run_far_ahead_of_a_slow_consumer(stack_factory):
    graph = ScriptedGraph([("updates", i) for i in range(50)])
    agen = await stream(stack_factory(), graph)

    await anext(agen)
    await asyncio.sleep(0.05)  # a slow consumer: the producer keeps going while it can

    assert graph.produced <= 4  # bounded queue (1) + the item in hand + one in flight
    await agen.aclose()


async def test_closing_the_stream_ends_the_producer_before_aclose_returns(stack_factory):
    graph = ScriptedGraph([("updates", i) for i in range(50)])
    agen = await stream(stack_factory(), graph)
    await anext(agen)

    await agen.aclose()

    assert not [t for t in asyncio.all_tasks() if t.get_name().startswith("rag-stream-")]
