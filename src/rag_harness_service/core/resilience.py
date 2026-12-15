"""Circuit breaker with a single-probe half-open state."""

import time
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import TypeVar

from rag_harness_service.core.exceptions import CircuitOpenError

T = TypeVar("T")


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int,
        reset_timeout_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if reset_timeout_s <= 0:
            raise ValueError("reset_timeout_s must be > 0")
        self.name = name
        self._threshold = failure_threshold
        self._reset_timeout_s = reset_timeout_s
        self._clock = clock
        self._failures = 0
        self._opened_at: float | None = None
        self._probe_in_flight = False

    @property
    def state(self) -> BreakerState:
        if self._opened_at is None:
            return BreakerState.CLOSED
        if self._timeout_elapsed():
            return BreakerState.HALF_OPEN
        return BreakerState.OPEN

    def seconds_until_probe(self) -> float:
        """Seconds until a call may be let through as the probe; 0 when closed or half-open."""
        if self._opened_at is None:
            return 0.0
        return max(0.0, self._reset_timeout_s - (self._clock() - self._opened_at))

    def _timeout_elapsed(self) -> bool:
        assert self._opened_at is not None
        return self._clock() - self._opened_at >= self._reset_timeout_s

    def _open(self) -> None:
        self._opened_at = self._clock()

    async def call(self, fn: Callable[[], Awaitable[T]]) -> T:
        # No await between the check and the claim, so the probe slot is race-free on one loop.
        is_probe = False
        if self._opened_at is not None:
            if not self._timeout_elapsed() or self._probe_in_flight:
                raise CircuitOpenError(
                    f"circuit '{self.name}' is open", details={"breaker": self.name}
                )
            self._probe_in_flight = True
            is_probe = True
        try:
            result = await fn()
        except Exception:
            if is_probe:
                self._open()  # fresh timer
            else:
                self._failures += 1
                if self._failures >= self._threshold:
                    self._open()
            raise
        else:
            self._failures = 0
            self._opened_at = None
            return result
        finally:
            if is_probe:
                self._probe_in_flight = False


class BreakerRegistry:
    def __init__(
        self,
        *,
        failure_threshold: int,
        reset_timeout_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._threshold = failure_threshold
        self._reset_timeout_s = reset_timeout_s
        self._clock = clock
        self._breakers: dict[str, CircuitBreaker] = {}

    def get(self, name: str) -> CircuitBreaker:
        breaker = self._breakers.get(name)
        if breaker is None:
            breaker = CircuitBreaker(
                name,
                failure_threshold=self._threshold,
                reset_timeout_s=self._reset_timeout_s,
                clock=self._clock,
            )
            self._breakers[name] = breaker
        return breaker
