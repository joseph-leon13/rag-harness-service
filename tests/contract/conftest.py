"""Contract-test pattern: every contract test runs against the in-memory reference AND Postgres.

A contract test takes the `repos` fixture and uses repos.vectors / .jobs / .traces / .feedback /
.eval_dataset / .episodes / .flags; the fixture is parametrized over both backends. The Postgres
parameter is marked `postgres` (skipped when no test database is configured) and runs as the
RLS-bound `rag_app` role, so a repository method that forgets tenant scoping fails its contract
test. Postgres repository classes are built lazily, so a slice's tests pass as soon as ITS class
exists.
"""

import importlib
from collections.abc import AsyncIterator
from datetime import timedelta
from typing import Any

import psycopg
import pytest

from rag_harness_service.core.flags import InMemoryFlagStore
from rag_harness_service.harness.memory.episodic import InMemoryEpisodicMemory
from rag_harness_service.repositories.memory import (
    InMemoryEvalDatasetRepository,
    InMemoryFeedbackRepository,
    InMemoryJobRepository,
    InMemoryTraceRepository,
    InMemoryVectorRepository,
)
from rag_harness_service.repositories.postgres.database import PostgresDatabase
from tests.pgtest import PgUrls, open_test_database

POSTGRES_CLASSES = {
    "vectors": "rag_harness_service.repositories.postgres.vector:PostgresVectorRepository",
    "jobs": "rag_harness_service.repositories.postgres.jobs:PostgresJobRepository",
    "traces": "rag_harness_service.repositories.postgres.records:PostgresTraceRepository",
    "feedback": "rag_harness_service.repositories.postgres.records:PostgresFeedbackRepository",
    "eval_dataset": (
        "rag_harness_service.repositories.postgres.records:PostgresEvalDatasetRepository"
    ),
    "episodes": "rag_harness_service.repositories.postgres.records:PostgresEpisodicMemory",
    "flags": "rag_harness_service.repositories.postgres.flags:PostgresFlagStore",
}


class MemoryRepos:
    backend = "memory"
    db = None

    def __init__(self) -> None:
        self.eval_dataset = InMemoryEvalDatasetRepository()
        self.jobs = InMemoryJobRepository()
        self.vectors = InMemoryVectorRepository(jobs=self.jobs)
        self.traces = InMemoryTraceRepository()
        self.feedback = InMemoryFeedbackRepository(eval_dataset=self.eval_dataset)
        self.episodes = InMemoryEpisodicMemory()
        self.flags = InMemoryFlagStore()

    def age_job_lease(self, tenant_id: str, job_id: str, seconds: float) -> None:
        """Make the job's lease `seconds` older (the sweep floors its lease, so tests age leases
        instead of sleeping)."""
        self.jobs._leases[(tenant_id, job_id)] -= timedelta(seconds=seconds)


class PostgresRepos:
    """Lazy, so a slice's contract tests pass as soon as ITS class exists."""

    backend = "postgres"

    def __init__(self, db: PostgresDatabase, admin_url: str) -> None:
        self.db = db
        self._admin_url = admin_url
        self._built: dict[str, Any] = {}

    def age_job_lease(self, tenant_id: str, job_id: str, seconds: float) -> None:
        """Same as the in-memory helper, through the owner connection (rag_app has no way to set
        lease_at to the past, by design)."""
        with psycopg.connect(self._admin_url, autocommit=True) as conn:
            conn.execute(
                "UPDATE rag.ingest_jobs SET lease_at = lease_at - make_interval(secs => %s) "
                "WHERE tenant_id = %s AND job_id = %s",
                (seconds, tenant_id, job_id),
            )

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or name not in POSTGRES_CLASSES:
            raise AttributeError(name)
        if name not in self._built:
            module, _, cls = POSTGRES_CLASSES[name].partition(":")
            self._built[name] = getattr(importlib.import_module(module), cls)(self.db)
        return self._built[name]


@pytest.fixture(params=["memory", pytest.param("postgres", marks=pytest.mark.postgres)])
def backend(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture
def pg_target(backend: str, request: pytest.FixtureRequest) -> PgUrls | None:
    # sync fixture: getfixturevalue here never re-enters the event loop
    return None if backend == "memory" else request.getfixturevalue("pg_clean")


@pytest.fixture
async def repos(pg_target: PgUrls | None) -> AsyncIterator[MemoryRepos | PostgresRepos]:
    if pg_target is None:
        yield MemoryRepos()
    else:
        async with open_test_database(pg_target.app) as db:
            yield PostgresRepos(db, pg_target.admin)
