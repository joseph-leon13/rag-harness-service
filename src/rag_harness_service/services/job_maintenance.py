"""Lease heartbeat, stale-job claim/resume and sweep for durable ingest jobs.

Every pass heartbeats this process's own active jobs FIRST, then claims stale jobs (resuming them
through the injected `resume` callback), then sweeps SECOND. Claiming refreshes the lease, so the
sweep cannot fail a just-claimed job; and job-maintenance never sweeps a job this process is
working on. Only jobs nobody refreshes, that have no (resumable) upload, or whose recoveries are
exhausted, are failed."""

import asyncio
import contextlib
import logging
import random
from collections.abc import Awaitable, Callable, Sequence
from typing import Final

from rag_harness_service.repositories.base import JobRepository

logger = logging.getLogger(__name__)

JITTER_FRACTION: Final = 0.1  # each tick sleeps heartbeat_seconds +/- 10%, so replicas desync

# With recovery wired, the sweep waits this extra fraction of the lease. A job the sweep can see was
# then already stale when the claim ran (unless a pass takes longer than half a lease), so it was
# claimed, or it has no bytes or no recovery budget left: a job that only turned stale during the
# resume can never be swept with its bytes still recoverable.
SWEEP_MARGIN_FRACTION: Final = 0.5

ResumeCallback = Callable[[Sequence[tuple[str, str]]], Awaitable[int]]


class JobMaintenance:
    def __init__(
        self,
        *,
        jobs: JobRepository,
        active_jobs: Callable[[], Sequence[tuple[str, str]]],
        lease_seconds: float,
        heartbeat_seconds: float,
        resume: ResumeCallback | None = None,
        max_recoveries: int = 2,
        recovery_batch: int = 10,
    ) -> None:
        self._jobs = jobs
        self._active_jobs = active_jobs
        self._resume = resume
        self._lease_seconds = lease_seconds
        self._heartbeat_seconds = heartbeat_seconds
        self._max_recoveries = max_recoveries
        self._recovery_batch = recovery_batch
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        """Run the startup sweep, then start the periodic loop. Idempotent."""
        if self._task is not None:
            return
        await self._tick()
        self._task = asyncio.create_task(self._loop(), name="job-maintenance")

    async def run_once(self) -> tuple[int, int, int]:
        """One heartbeat -> claim/resume -> sweep pass; returns (heartbeats, claimed, failed).

        The ordering is load-bearing: the heartbeat refreshes this process's own jobs first, and
        claiming refreshes the lease of the jobs it claims, so the sweep that follows cannot fail
        them. A claim that fills the whole batch may have left more recoverable jobs unclaimed, and
        the sweep fails EVERY stale job, so that pass skips the sweep; later passes claim the rest
        and the sweep runs once a claim comes back short of the batch."""
        refreshed = await self._jobs.heartbeat(list(self._active_jobs()))
        claimed = 0
        sweep_lease = self._lease_seconds
        if self._resume is not None:
            sweep_lease = self._lease_seconds * (1 + SWEEP_MARGIN_FRACTION)
            keys = await self._jobs.claim_stale(
                lease_seconds=self._lease_seconds,
                max_recoveries=self._max_recoveries,
                limit=self._recovery_batch,
            )
            claimed = len(keys)
            await self._resume(keys)
            if claimed >= self._recovery_batch:
                return refreshed, claimed, 0
        failed = await self._jobs.fail_stale(lease_seconds=sweep_lease)
        return refreshed, claimed, failed

    async def stop(self) -> None:
        """Cancel the loop and wait for it; safe to call twice or without start()."""
        task, self._task = self._task, None
        if task is None:
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def _tick(self) -> None:
        """A failing pass (database blip) is logged and retried next tick, never fatal."""
        try:
            refreshed, claimed, failed = await self.run_once()
        except Exception:
            logger.exception("job maintenance pass failed; retrying next tick")
            return
        if claimed:
            logger.info("resumed %d stale ingest job(s)", claimed)
        if failed:
            logger.warning("failed %d stale ingest job(s) as interrupted", failed)
        logger.debug(
            "job maintenance: heartbeats=%d claimed=%d failed=%d", refreshed, claimed, failed
        )

    async def _loop(self) -> None:
        while True:
            jitter = 1 + random.uniform(-JITTER_FRACTION, JITTER_FRACTION)  # noqa: S311
            await asyncio.sleep(self._heartbeat_seconds * jitter)
            await self._tick()
