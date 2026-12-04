"""Lease heartbeat and stale-job sweep for durable ingest jobs.

Every pass heartbeats this process's own active jobs FIRST and sweeps SECOND, so a job this
process is working on can never be swept by its own sweep. A job another live replica heartbeats
keeps a fresh lease and survives too. Only jobs nobody refreshes for lease_seconds are failed."""

import asyncio
import contextlib
import logging
import random
from collections.abc import Callable, Sequence
from typing import Final

from rag_harness_service.repositories.base import JobRepository

logger = logging.getLogger(__name__)

JITTER_FRACTION: Final = 0.1  # each tick sleeps heartbeat_seconds +/- 10%, so replicas desync


class JobMaintenance:
    def __init__(
        self,
        *,
        jobs: JobRepository,
        active_jobs: Callable[[], Sequence[tuple[str, str]]],
        lease_seconds: float,
        heartbeat_seconds: float,
    ) -> None:
        self._jobs = jobs
        self._active_jobs = active_jobs
        self._lease_seconds = lease_seconds
        self._heartbeat_seconds = heartbeat_seconds
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        """Run the startup sweep, then start the periodic loop. Idempotent."""
        if self._task is not None:
            return
        await self._tick()
        self._task = asyncio.create_task(self._loop(), name="job-maintenance")

    async def run_once(self) -> tuple[int, int]:
        """One heartbeat-then-sweep pass; returns (heartbeats, failed)."""
        refreshed = await self._jobs.heartbeat(list(self._active_jobs()))
        failed = await self._jobs.fail_stale(lease_seconds=self._lease_seconds)
        return refreshed, failed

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
            refreshed, failed = await self.run_once()
        except Exception:
            logger.exception("job maintenance pass failed; retrying next tick")
            return
        if failed:
            logger.warning("failed %d stale ingest job(s) as interrupted", failed)
        logger.debug("job maintenance: heartbeats=%d failed=%d", refreshed, failed)

    async def _loop(self) -> None:
        while True:
            jitter = 1 + random.uniform(-JITTER_FRACTION, JITTER_FRACTION)  # noqa: S311
            await asyncio.sleep(self._heartbeat_seconds * jitter)
            await self._tick()
