"""Twin-world invariance of the retrieval pipeline on real Postgres: legs, native scores, stale
counts, parent blocks and fused output, for every dimension.

One world per scenario: the visible documents are observed, then each dimension's hidden documents
are added, the same observation is repeated and they are removed again. Statistics are computed at
query time, so removing them restores the visible world. Scores are compared at 1e-12 relative
tolerance, everything else exactly. Also proves the harness sees a dropped scope fragment in every
statement of repositories/postgres/visible.py (dense, the lexical and identifier visibility CTE,
parents, both stale counts, one document, visible ids), and a lexical leg that returns hidden rows
while its statistics stay scoped."""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import pytest

from rag_harness_service.repositories.postgres import visible
from rag_harness_service.repositories.postgres.database import PostgresDatabase
from rag_harness_service.repositories.postgres.jobs import PostgresJobRepository
from rag_harness_service.repositories.postgres.uploads import PostgresBlobStore
from rag_harness_service.repositories.postgres.vector import PostgresVectorRepository
from rag_harness_service.services.ingestion import IngestionService
from rag_harness_service.services.rag import RagService
from tests.authzhelpers import default_engine
from tests.harness.conftest import Stack, stack_factory  # noqa: F401
from tests.leakage.leakage_harness import (
    ATTRIBUTES,
    CLASSIFICATION_AND_ATTRIBUTES,
    DIMENSIONS,
    SCENARIOS,
    Dimension,
    Scenario,
    World,
    flatten,
    observe_pipeline,
    scrub,
)
from tests.retrievalhelpers import tech_profile

pytestmark = pytest.mark.postgres

RELATIVE_TOLERANCE = 1e-12
SCENARIO_BY_NAME = {scenario.name: scenario for scenario in SCENARIOS}


def close_differences(left: Any, right: Any) -> list[str]:
    """Like `differences`, but two floats may differ by the relative tolerance."""
    a, b = flatten(scrub(left)), flatten(scrub(right))
    missing = object()
    found = []
    for path in sorted(set(a) | set(b)):
        x, y = a.get(path, missing), b.get(path, missing)
        if isinstance(x, float) and isinstance(y, float):
            same = math.isclose(x, y, rel_tol=RELATIVE_TOLERANCE, abs_tol=0.0)
        else:
            same = type(x) is type(y) and x == y
        if not same:
            found.append(f"{path}: visible-world={x!r} hidden-world={y!r}")
    return found


async def visible_world(
    build: Callable[..., Stack], db: PostgresDatabase, scenario: Scenario
) -> World:
    """A world whose documents, ingestion and retrieval all live in Postgres. Only the retrieval
    paths are rewired: the stack's graph is not used here."""
    stack = build(profile=tech_profile(), retrieval_identifier_enabled=True)
    vectors = PostgresVectorRepository(db)
    deps = replace(stack.deps, vectors=vectors)
    service = RagService(
        graph=stack.graph,
        deps=deps,
        traces=stack.traces,
        episodic=stack.episodic,
        flags=stack.flags,
    )
    stack = replace(stack, vectors=vectors, deps=deps, service=service)
    ingestion = IngestionService(
        policy=default_engine(),
        settings=stack.settings,
        vectors=vectors,
        jobs=PostgresJobRepository(db),
        blobs=PostgresBlobStore(db),
        models=stack.provider,
        breakers=deps.breakers,
        profile=deps.profile,
    )
    dimension = DIMENSIONS["classification"]  # visible placement is the same for every dimension
    world = World(
        stack=stack,
        ingestion=ingestion,
        caller=dimension.caller,
        scenario=scenario,
        dimension=dimension,
        hidden_present=False,
    )
    for doc in scenario.visible:
        await world.ingest(doc, dimension.visible)
    for raw in scenario.visible_raw:
        await world.ingest_raw(raw, dimension.visible)
    return world


async def add_hidden(world: World, dimension: Dimension) -> list[tuple[str, str]]:
    """Stores the scenario's hidden documents along `dimension`; returns (tenant, doc_id)."""
    stored: list[tuple[str, str]] = []
    for index, doc in enumerate(world.scenario.hidden):
        placement = dimension.hidden[index % len(dimension.hidden)]
        await world.ingest(doc, placement)
        stored.append((placement.tenant_id, doc.doc_id))
    for index, raw in enumerate(world.scenario.hidden_raw):
        placement = dimension.hidden[index % len(dimension.hidden)]
        await world.ingest_raw(raw, placement)
        stored.append((placement.tenant_id, raw.doc_id))
    # positive control: the hidden documents are really in the database
    assert stored
    for tenant_id, doc_id in stored:
        assert await world.stack.vectors.get_document_unscoped(tenant_id, doc_id) is not None
    return stored


async def remove_hidden(world: World, stored: list[tuple[str, str]]) -> None:
    for tenant_id, doc_id in stored:
        assert await world.stack.vectors.delete_document(tenant_id, doc_id)


async def differences_per_dimension(
    world: World, dimension_names: tuple[str, ...]
) -> dict[str, list[str]]:
    questions = world.scenario.questions
    baseline = {q: await observe_pipeline(world, q) for q in questions}
    for observation in baseline.values():  # positive control: the comparison is not vacuous
        assert observation["chunks"] and observation["retrieve_only"]
    found: dict[str, list[str]] = {}
    for name in dimension_names:
        stored = await add_hidden(world, DIMENSIONS[name])
        found[name] = [
            f"{question!r}: {line}"
            for question in questions
            for line in close_differences(
                baseline[question], await observe_pipeline(world, question)
            )
        ]
        await remove_hidden(world, stored)
    return found


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s.name for s in SCENARIOS])
async def test_the_postgres_pipeline_is_identical_with_and_without_hidden_documents(
    stack_factory,  # noqa: F811
    pg_db: PostgresDatabase,
    scenario,
):
    world = await visible_world(stack_factory, pg_db, scenario)
    if scenario.visible_raw:
        reads = (await observe_pipeline(world, scenario.questions[0]))["legs"]["repository_reads"]
        assert reads["stale_embedding_chunks"] == 1 and reads["stale_analyzer_chunks"] == 1
        assert list(reads["parent_blocks"]) == ["rv-parented/p1"]

    found = await differences_per_dimension(world, tuple(DIMENSIONS))

    assert {name: lines for name, lines in found.items() if lines} == {}


def test_the_tolerance_accepts_rounding_and_nothing_else():
    assert close_differences({"score": 0.3}, {"score": 0.1 + 0.2}) == []
    assert close_differences({"score": 0.3}, {"score": 0.3 * (1 + 1e-9)}) != []
    assert close_differences({"n": 1}, {"n": 1.0}) != []
    assert close_differences({"ids": ["a"]}, {"ids": ["a", "b"]}) != []


# ------------------------------------------------------------------------------------ mutants


def _edit(patcher: Any, statement: str, old: str, new: str) -> None:
    """Rewrites one statement of the visibility module; refuses an edit that matches nothing."""
    original = getattr(visible, statement)
    assert original.count(old) == 1, f"{statement} no longer contains {old!r}"
    patcher.setattr(visible, statement, original.replace(old, new))


def _drop_scope(*statements: str) -> Callable[[Any], None]:
    def install(patcher: Any) -> None:
        for statement in statements:
            _edit(patcher, statement, "AND {scope}", "AND TRUE")

    return install


_UNSCOPED_CHUNKS = """c.tenant_id = %(tenant)s AND c.embedding_model = %(model)s
  AND c.embedding_dim = %(dim)s AND c.analyzer_version = %(av)s"""


def _lexical_n_over_tenant(patcher: Any) -> None:
    _edit(
        patcher,
        "_LEXICAL_SQL",
        "avg(term_count)::float8 AS avgdl FROM visible)",
        f"avg(term_count)::float8 AS avgdl FROM rag.chunks c WHERE {_UNSCOPED_CHUNKS})",
    )


def _lexical_df_over_tenant(patcher: Any) -> None:
    _edit(
        patcher,
        "_LEXICAL_SQL",
        "df AS MATERIALIZED (SELECT term_key, count(*)::float8 AS df "
        "FROM postings GROUP BY term_key)",
        "df AS MATERIALIZED (\n"
        "  SELECT q.term_key, count(DISTINCT (t.doc_id, t.chunk_id))::float8 AS df\n"
        "  FROM rag.chunk_terms t JOIN q ON q.term = t.term\n"
        "  JOIN rag.chunks c ON c.tenant_id = t.tenant_id AND c.doc_id = t.doc_id\n"
        "    AND c.chunk_id = t.chunk_id\n"
        f"  WHERE {_UNSCOPED_CHUNKS}\n"
        "  GROUP BY q.term_key)",
    )


def _lexical_results_unfiltered(patcher: Any) -> None:
    """The statistics keep reading `visible`; the returned rows do not."""
    candidates = visible._VISIBLE_CTE.replace("visible AS", "candidates AS").replace(
        "AND {scope}", "AND TRUE"
    )
    _edit(patcher, "_LEXICAL_SQL", "stats AS MATERIALIZED (", f"{candidates.strip()},\nstats AS (")
    _edit(
        patcher,
        "_LEXICAL_SQL",
        "JOIN visible v ON v.doc_id = t.doc_id",
        "JOIN candidates v ON v.doc_id = t.doc_id",
    )
    _edit(
        patcher,
        "_LEXICAL_SQL",
        "JOIN visible v ON v.doc_id = sc.doc_id",
        "JOIN candidates v ON v.doc_id = sc.doc_id",
    )
    _edit(
        patcher,
        "_LEXICAL_SQL",
        "count(*)::float8 AS df FROM postings",
        "count(*) FILTER (WHERE (doc_id, chunk_id) IN (SELECT doc_id, chunk_id FROM visible))"
        "::float8 AS df FROM postings",
    )


@dataclass(frozen=True)
class PgMutant:
    install: Callable[[Any], None]
    scenario: str  # the scenario built to expose it
    # tenant is absent: it is a separate predicate (and row-level security), not the scope
    dimensions: tuple[str, ...] = CLASSIFICATION_AND_ATTRIBUTES


STALE = "stale_and_parented_hidden_documents"
PG_MUTANTS: dict[str, PgMutant] = {
    "dense drops the scope fragment": PgMutant(
        _drop_scope("_SEARCH_SQL"), "best_dense_match_is_hidden"
    ),
    "lexical N and avgdl over the tenant": PgMutant(
        _lexical_n_over_tenant, "rare_term_shifts_bm25_statistics"
    ),
    "lexical df over the tenant": PgMutant(
        _lexical_df_over_tenant, "rare_term_shifts_bm25_statistics"
    ),
    "identifiers drop the scope fragment": PgMutant(
        _drop_scope("_IDENTIFIER_SQL"), "identifier_only_in_hidden"
    ),
    "lexical returns hidden rows": PgMutant(
        _lexical_results_unfiltered, "hidden_text_would_dominate_fusion"
    ),
    "parents drop the scope fragment": PgMutant(_drop_scope("_PARENTS_SQL"), STALE),
    "stale embedding count drops the scope fragment": PgMutant(
        _drop_scope("STALE_EMBEDDINGS_SQL"), STALE
    ),
    "stale analyzer count drops the scope fragment": PgMutant(
        _drop_scope("STALE_ANALYZER_SQL"), STALE
    ),
    "document read drops the scope fragment": PgMutant(
        _drop_scope("_VISIBLE_DOCUMENT_SQL"), "best_dense_match_is_hidden"
    ),
    "visible ids drop the scope fragment": PgMutant(
        _drop_scope("_VISIBLE_DOC_IDS_SQL"), "best_dense_match_is_hidden"
    ),
}


@pytest.mark.parametrize("mutant", list(PG_MUTANTS))
async def test_the_postgres_observation_detects_each_mutant(
    stack_factory,  # noqa: F811
    pg_db: PostgresDatabase,
    monkeypatch,
    mutant,
):
    entry = PG_MUTANTS[mutant]
    assert set(ATTRIBUTES) <= set(entry.dimensions)
    world = await visible_world(stack_factory, pg_db, SCENARIO_BY_NAME[entry.scenario])
    entry.install(monkeypatch)

    found = await differences_per_dimension(world, entry.dimensions)

    assert [name for name, lines in found.items() if not lines] == [], f"{mutant!r} unnoticed"
