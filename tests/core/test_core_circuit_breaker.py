import asyncio

import pytest

from rag_harness_service.core.exceptions import CircuitOpenError
from rag_harness_service.core.resilience import BreakerRegistry, BreakerState, CircuitBreaker


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


async def boom():
    raise RuntimeError("down")


async def fine():
    return "ok"


def make(clock, threshold=3, timeout=10.0):
    return CircuitBreaker(
        "chat:x", failure_threshold=threshold, reset_timeout_s=timeout, clock=clock
    )


async def trip(breaker, n):
    for _ in range(n):
        with pytest.raises(RuntimeError):
            await breaker.call(boom)


async def test_opens_after_n_failures_and_rejects():
    clock = Clock()
    b = make(clock)
    await trip(b, 2)
    assert b.state is BreakerState.CLOSED
    await trip(b, 1)
    assert b.state is BreakerState.OPEN
    called = False

    async def spy():
        nonlocal called
        called = True

    with pytest.raises(CircuitOpenError):
        await b.call(spy)
    assert not called


async def test_success_resets_failure_count():
    b = make(Clock())
    await trip(b, 2)
    assert await b.call(fine) == "ok"
    await trip(b, 2)
    assert b.state is BreakerState.CLOSED


async def test_half_open_after_timeout_and_probe_success_closes():
    clock = Clock()
    b = make(clock)
    await trip(b, 3)
    clock.now += 9.9
    assert b.state is BreakerState.OPEN
    clock.now += 0.2
    assert b.state is BreakerState.HALF_OPEN
    assert await b.call(fine) == "ok"
    assert b.state is BreakerState.CLOSED
    await trip(b, 2)  # failure count restarted
    assert b.state is BreakerState.CLOSED


async def test_exactly_one_concurrent_probe():
    clock = Clock()
    b = make(clock)
    await trip(b, 3)
    clock.now += 11
    release = asyncio.Event()
    started = asyncio.Event()

    async def held():
        started.set()
        await release.wait()
        return "probe"

    probe = asyncio.create_task(b.call(held))
    await started.wait()
    assert b.state is BreakerState.HALF_OPEN
    with pytest.raises(CircuitOpenError):
        await b.call(fine)
    release.set()
    assert await probe == "probe"
    assert b.state is BreakerState.CLOSED


async def test_probe_failure_reopens_with_fresh_timer():
    clock = Clock()
    b = make(clock)
    await trip(b, 3)
    clock.now += 11
    with pytest.raises(RuntimeError):
        await b.call(boom)
    assert b.state is BreakerState.OPEN
    clock.now += 9.9  # measured from the probe failure, not the first open
    with pytest.raises(CircuitOpenError):
        await b.call(fine)
    clock.now += 0.2
    assert b.state is BreakerState.HALF_OPEN
    assert await b.call(fine) == "ok"


async def test_cancelled_probe_releases_slot_without_closing():
    clock = Clock()
    b = make(clock)
    await trip(b, 3)
    clock.now += 11
    started = asyncio.Event()

    async def hang():
        started.set()
        await asyncio.Event().wait()

    task = asyncio.create_task(b.call(hang))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert b.state is BreakerState.HALF_OPEN
    assert await b.call(fine) == "ok"


def test_invalid_config():
    with pytest.raises(ValueError):
        make(Clock(), threshold=0)
    with pytest.raises(ValueError):
        make(Clock(), timeout=0)


async def test_registry_returns_same_breaker_per_name():
    r = BreakerRegistry(failure_threshold=1, reset_timeout_s=5, clock=Clock())
    assert r.get("chat:a") is r.get("chat:a")
    assert r.get("chat:a") is not r.get("embed:a")
    await trip(r.get("chat:a"), 1)
    assert r.get("chat:a").state is BreakerState.OPEN
    assert r.get("embed:a").state is BreakerState.CLOSED
