"""What a reader sees while a document is replaced: one statement, and the whole retrieval path."""

import asyncio
import re
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from rag_harness_service.core.resilience import BreakerRegistry
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.repositories.base import Bm25Params
from rag_harness_service.repositories.postgres.database import PostgresDatabase
from rag_harness_service.repositories.postgres.vector import PostgresVectorRepository
from rag_harness_service.retrieval.config import RetrievalConfig
from rag_harness_service.retrieval.contracts import RetrievalRequest
from rag_harness_service.retrieval.deps import RetrievalDeps
from rag_harness_service.retrieval.pipeline import run_retrieval
from tests.authzhelpers import scope_allowing
from tests.fakes import FakeModelProvider, HashingEmbeddings, make_settings
from tests.pg.ingest_helpers import (
    ANALYZER,
    DOC,
    MODEL,
    PARENT_ID,
    PROFILE,
    TENANT,
    WAIT_S,
    Gate,
    NoTransactionDatabase,
    PausingDatabase,
    upsert,
)
from tests.pgtest import PgUrls

pytestmark = pytest.mark.postgres

QUESTION = "compressor E1333"
SCOPE = scope_allowing(TENANT, frozenset({Classification.PUBLIC, Classification.INTERNAL}))


def versions_in(texts: list[str]) -> set[str]:
    return {match for text in texts for match in re.findall(r"version\d", text)}


async def each_read(repo: PostgresVectorRepository) -> dict[str, list[str]]:
    """The four reads retrieval makes, each one statement; the texts each returned."""
    vector = HashingEmbeddings().embed_query(QUESTION)
    stamps: dict[str, Any] = {"analyzer_version": ANALYZER.version, "embedding_model": MODEL}
    common: dict[str, Any] = {"query_embedding": vector, "scope": SCOPE, "top_k": 10}
    dense = await repo.search(TENANT, vector, embedding_model=MODEL, scope=SCOPE, top_k=10)
    lexical = await repo.search_lexical(
        TENANT,
        ANALYZER.query_terms(QUESTION),
        params=Bm25Params(k1=1.2, b=0.75),
        **stamps,
        **common,
    )
    identifier = await repo.search_identifiers(
        TENANT, list(ANALYZER.query_identifiers(QUESTION)), **stamps, **common
    )
    parents = await repo.get_parent_blocks(TENANT, [(DOC, PARENT_ID)], scope=SCOPE)
    return {
        "dense": [hit.chunk.text for hit in dense],
        "lexical": [hit.chunk.text for hit in lexical],
        "identifier": [hit.chunk.text for hit in identifier],
        "parents": list(parents.values()),
    }


async def read_during_replacement(
    writer_db: Any, reader: PostgresVectorRepository
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """(reads while version 2 is written but not committed, reads after it committed)."""
    gate = Gate()
    writer = PostgresVectorRepository(PausingDatabase(writer_db, gate))
    task = asyncio.create_task(upsert(writer, 2))
    try:
        await asyncio.wait_for(gate.reached.wait(), WAIT_S)
        during = await asyncio.wait_for(each_read(reader), WAIT_S)  # readers do not block
    finally:
        gate.release.set()
        await asyncio.wait_for(task, WAIT_S)
    return during, await each_read(reader)


async def test_each_statement_sees_all_of_one_version(
    pg_clean: PgUrls, pg_db: PostgresDatabase
) -> None:
    repo = PostgresVectorRepository(pg_db)
    await upsert(repo, 1)

    during, after = await read_during_replacement(pg_db, repo)

    for reads, version, chunks in ((during, "version1", 2), (after, "version2", 3)):
        assert {name: versions_in(texts) for name, texts in reads.items()} == {
            name: {version} for name in reads
        }
        assert [len(reads[name]) for name in ("dense", "lexical", "identifier")] == [chunks] * 3


async def test_mutant_without_a_transaction_exposes_the_uncommitted_version(
    pg_clean: PgUrls, pg_db: PostgresDatabase
) -> None:
    repo = PostgresVectorRepository(pg_db)
    await upsert(repo, 1)
    during, _ = await read_during_replacement(NoTransactionDatabase(pg_db), repo)
    assert versions_in(during["dense"]) == {"version2"}


class ReplaceAfterDense(PostgresVectorRepository):
    """Commits version 2 between the dense search and whatever retrieval reads next."""

    def __init__(self, db: PostgresDatabase, replace: Callable[[], Awaitable[Any]]) -> None:
        super().__init__(db)
        self._replace, self.replaced = replace, False

    async def search(self, *args: Any, **kwargs: Any) -> Any:
        hits = await super().search(*args, **kwargs)
        await self._replace()
        self.replaced = True
        return hits


async def retrieve_across_a_replacement(
    db: PostgresDatabase, config: RetrievalConfig, **old: Any
) -> list[Any]:
    await upsert(PostgresVectorRepository(db), 1, **old)
    repo = ReplaceAfterDense(db, lambda: upsert(PostgresVectorRepository(db), 2))
    deps = RetrievalDeps(
        settings=make_settings(),
        vectors=repo,
        models=FakeModelProvider(embeddings=HashingEmbeddings()),
        breakers=BreakerRegistry(failure_threshold=5, reset_timeout_s=30),
        profile=PROFILE,
    )
    outcome = await run_retrieval(deps, RetrievalRequest(TENANT, SCOPE, QUESTION, 10, config))
    if not (repo.replaced and outcome.chunks):
        pytest.fail("the scenario did not run")
    return outcome.chunks


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="each retrieval leg is its own transaction, so fusion can mix two versions",
)
async def test_retrieval_legs_never_mix_versions(pg_clean: PgUrls, pg_db: PostgresDatabase) -> None:
    config = RetrievalConfig(lexical=True, collapse_parents=False)
    chunks = await retrieve_across_a_replacement(pg_db, config)
    assert len(versions_in([chunk["text"] for chunk in chunks])) == 1


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="parent text is read in a later transaction than the row it replaces",
)
async def test_parent_text_comes_from_the_version_that_was_searched(
    pg_clean: PgUrls, pg_db: PostgresDatabase
) -> None:
    chunks = await retrieve_across_a_replacement(pg_db, RetrievalConfig())
    assert versions_in([chunk["text"] for chunk in chunks]) == {"version1"}


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="new parent text keeps the classification of the older searched row",
)
async def test_a_chunk_is_labelled_with_the_classification_of_its_text(
    pg_clean: PgUrls, pg_db: PostgresDatabase
) -> None:
    chunks = await retrieve_across_a_replacement(
        pg_db, RetrievalConfig(), classification=Classification.PUBLIC
    )
    if chunks[0]["text"] != "parent block of version2":  # version 2 is internal
        pytest.fail("the scenario did not run")
    assert chunks[0]["classification"] == "internal"
