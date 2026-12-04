"""Proves the contract-test fixtures: both backends expose the same repository surface."""

import pytest

from rag_harness_service.core.flags import FlagStore
from rag_harness_service.repositories.base import (
    EpisodicMemoryRepository,
    EvalDatasetRepository,
    FeedbackRepository,
    JobRepository,
    TraceRepository,
    VectorRepository,
)
from tests.contract.conftest import POSTGRES_CLASSES, PostgresRepos

EXPECTED_TYPES = {
    "vectors": VectorRepository,
    "jobs": JobRepository,
    "traces": TraceRepository,
    "feedback": FeedbackRepository,
    "eval_dataset": EvalDatasetRepository,
    "episodes": EpisodicMemoryRepository,
    "flags": FlagStore,
}


def test_pattern_covers_every_repository() -> None:
    assert set(POSTGRES_CLASSES) == set(EXPECTED_TYPES)


@pytest.mark.parametrize("name", sorted(EXPECTED_TYPES))
async def test_both_backends_expose_each_repository_by_its_abc(repos, name: str) -> None:
    assert isinstance(getattr(repos, name), EXPECTED_TYPES[name])


async def test_postgres_backend_runs_as_the_rls_bound_role(repos) -> None:
    if repos.backend == "memory":
        pytest.skip("postgres-only")
    async with repos.db.global_tx() as cur:
        await cur.execute("SELECT current_user AS u")
        assert (await cur.fetchone())["u"] == "rag_app"


async def test_lazy_postgres_repos_reject_unknown_names() -> None:
    repos = PostgresRepos(db=None, admin_url="")  # type: ignore[arg-type]  # never touched: names are refused
    with pytest.raises(AttributeError):
        _ = repos.not_a_repository
    with pytest.raises(AttributeError):
        _ = repos._private
