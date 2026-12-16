"""The benchmark runner's keyword-only and hybrid configs on real Postgres: the same tiny run as on
the memory backend, scored from the stored postings."""

from dataclasses import replace

import pytest

from rag_harness_service.repositories.postgres.database import PostgresDatabase
from rag_harness_service.repositories.postgres.vector import PostgresVectorRepository
from tests.evals_runner.test_evrun_retrieval import HYBRID, LEXICAL
from tests.evals_runner.test_evrun_runner import make_env, run_tiny
from tests.pgtest import PgUrls

pytestmark = pytest.mark.postgres


@pytest.mark.parametrize("config", [LEXICAL, HYBRID], ids=["lexical", "hybrid"])
async def test_the_eval_retrieval_configs_score_the_same_on_postgres_as_in_memory(
    tmp_path, pg_clean: PgUrls, pg_db: PostgresDatabase, config
) -> None:
    memory = await run_tiny(tmp_path, config=config)
    env = make_env()
    env.repos = replace(env.repos, vectors=PostgresVectorRepository(pg_db))

    postgres = await run_tiny(tmp_path, config=config, env=env)

    for name, summary in memory.summary.metrics.items():
        assert postgres.summary.metrics[name].mean == pytest.approx(summary.mean, abs=1e-9)
    assert postgres.summary.counts["hidden_leaks"] == 0
    assert postgres.summary.counts["permission_violations"] == 0
    assert postgres.manifest.index_fingerprint == memory.manifest.index_fingerprint
