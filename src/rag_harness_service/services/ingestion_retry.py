"""Job-level retry for ingest: does a whole `_ingest` re-run for a TRANSIENT failure (a model call
or a database blip).

This is the longer-horizon layer above the per-call SDK retry (`model_max_attempts`, sub-second
backoff). Re-running `_ingest` is safe: its one write is a transaction that also completes the job,
so it either stored nothing or the re-run is refused (JobNotActiveError).

Classification is by structured fields only, never message text (an SDK message may carry a
response body): the upstream `kind` from `describe_upstream_error`, and the SQLSTATE of a database
error. `is_transient` is the one place that decides.
"""

import hashlib

from rag_harness_service.core.exceptions import CircuitOpenError, IngestionError
from rag_harness_service.gateway.errors import describe_upstream_error
from rag_harness_service.repositories.postgres.transient import is_transient_database_error

# Upstream kinds that are safe to retry: the Gateway/model is momentarily unavailable or busy.
# "rejected" (4xx), "malformed" and "unknown" never retry.
TRANSIENT_KINDS = frozenset({"unreachable", "timeout", "server", "throttled"})


def _kind(exc: BaseException) -> str:
    try:
        return describe_upstream_error(exc)["kind"]
    except Exception:  # a hostile exception must not break the classification path
        return "unknown"


def is_transient(exc: BaseException) -> bool:
    """True only for a retryable upstream failure or database blip; everything else is permanent.

    CircuitOpenError is checked first: it is a ServiceError whose `describe_upstream_error` reports
    kind "unknown" (no status, no timeout/connect in its class names), but an open breaker is
    transient by definition (the breaker closes after `breaker_reset_seconds`).
    """
    if isinstance(exc, CircuitOpenError):
        return True
    if isinstance(exc, IngestionError):
        return False
    if is_transient_database_error(exc):
        return True
    return _kind(exc) in TRANSIENT_KINDS


def retry_delay(job_id: str, attempt: int, base: float, cap: float) -> float:
    """Exponential delay `min(cap, base * 2 ** (attempt - 1))` plus deterministic jitter.

    Jitter is in [0, 25%] of the capped exponential value, derived from
    sha256(f"{job_id}:{attempt}"), so it is reproducible for tests and stable across restarts.
    `attempt` starts at 1 for the delay after the first failure. The result never exceeds `cap`,
    so once the doubling reaches the cap every delay IS the cap (no jitter there); the cap is
    meant to sit well above the delays a default run reaches.
    """
    exponential = min(cap, base * 2 ** (attempt - 1))
    jitter_fraction = (
        int.from_bytes(hashlib.sha256(f"{job_id}:{attempt}".encode()).digest()[:8], "big") / 2**64
    )
    # jitter adds up to 25% of the exponential value, then the result is clamped so the delay
    # never exceeds `cap` even when the base doubling has already reached it.
    return min(cap, exponential * (1.0 + 0.25 * jitter_fraction))
