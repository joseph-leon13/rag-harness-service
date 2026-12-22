"""Shared pieces of the upsert, concurrency and read-consistency tests.

A "version" is one full set of rows for one document, marked so that any row can be traced to the
version that wrote it. `snapshot` reads all five tables as the schema owner, so "all of one version
or nothing" is one equality. `PausingDatabase` holds a repository write just before its COMMIT, and
`NoTransactionDatabase` is the mutant that commits after every statement."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import psycopg
from psycopg.rows import dict_row

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.domain_profile.loader import load_profile
from rag_harness_service.gateway.embeddings import embedding_identity
from rag_harness_service.models.domain import ChunkRecord, ParentBlock
from rag_harness_service.repositories.postgres.database import PostgresDatabase
from rag_harness_service.retrieval.lexical.analyzer import ProfileAnalyzer
from tests.fakes import HashingEmbeddings, make_settings

TENANT, DOC, OWNER = "acme", "d", "alice"
PROFILE = load_profile("builtin:tech_docs", chunk_size=300, chunk_overlap=30)
ANALYZER = ProfileAnalyzer.from_loaded(PROFILE)
MODEL = embedding_identity(make_settings().embedding_spec)
PARENT_ID = "t000p000"
WAIT_S = 10.0
EMPTY: dict[str, list[tuple[Any, ...]]] = {
    name: [] for name in ("documents", "chunks", "parents", "terms", "identifiers")
}


def text_of(version: int, index: int) -> str:
    return f"version{version} compressor E1333 row{index}"


def build(
    version: int, classification: Classification = Classification.INTERNAL
) -> tuple[list[ChunkRecord], list[ParentBlock]]:
    """Version N has N+1 chunks, so a leftover row of a longer version shows as an orphan."""
    chunks = []
    for index in range(version + 1):
        text = text_of(version, index)
        terms, term_count = ANALYZER.term_frequencies(text)
        chunks.append(
            ChunkRecord(
                tenant_id=TENANT,
                doc_id=DOC,
                chunk_id=f"{DOC}#{index:05d}",
                text=text,
                embedding=tuple(HashingEmbeddings().embed_query(text)),
                classification=classification,
                embedding_model=MODEL,
                analyzer_version=ANALYZER.version,
                terms=terms,
                term_count=term_count,
                identifiers=ANALYZER.identifiers(text),
                parent_id=PARENT_ID,
            )
        )
    return chunks, [ParentBlock(PARENT_ID, f"parent block of version{version}")]


async def upsert(
    repo: Any, version: int, *, guard: Any = None, job_id: str | None = None, **kwargs: Any
) -> int:
    chunks, parents = build(version, **kwargs)
    return await repo.upsert_document(
        TENANT,
        DOC,
        chunks,
        owner_user_id=OWNER,
        source_name=f"v{version}.md",
        parents=parents,
        chunker_version=PROFILE.chunker_version,
        guard=guard,
        job_id=job_id,
    )


def expected(version: int) -> dict[str, list[tuple[Any, ...]]]:
    chunks, parents = build(version)
    return {
        "documents": [(DOC, len(chunks), f"v{version}.md", "internal")],
        "chunks": [(c.chunk_id, c.text, c.parent_id) for c in chunks],
        "parents": [(p.parent_id, p.text) for p in parents],
        "terms": sorted((c.chunk_id, term, tf) for c in chunks for term, tf in c.terms.items()),
        "identifiers": sorted(
            (c.chunk_id, i.value, i.count) for c in chunks for i in c.identifiers
        ),
    }


_SNAPSHOT_SQL = {
    "documents": "SELECT doc_id, chunk_count, source_name, classification FROM rag.documents",
    "chunks": "SELECT chunk_id, text, parent_id FROM rag.chunks",
    "parents": "SELECT parent_id, text FROM rag.chunk_parents",
    "terms": "SELECT chunk_id, term, tf FROM rag.chunk_terms",
    "identifiers": "SELECT chunk_id, value, count FROM rag.chunk_identifiers",
}


def snapshot(admin_url: str) -> dict[str, list[tuple[Any, ...]]]:
    """Every committed row of the five document tables (the test database holds nothing else)."""
    with psycopg.connect(admin_url, autocommit=True) as conn:
        return {name: sorted(conn.execute(sql).fetchall()) for name, sql in _SNAPSHOT_SQL.items()}


class Gate:
    def __init__(self) -> None:
        self.reached, self.release = asyncio.Event(), asyncio.Event()


class PausingDatabase:
    """The real tenant transaction, held open after the repository's last statement."""

    def __init__(self, inner: Any, gate: Gate) -> None:
        self._inner, self._gate = inner, gate

    @asynccontextmanager
    async def tenant_tx(self, tenant_id: str) -> AsyncIterator[Any]:
        async with self._inner.tenant_tx(tenant_id) as cur:
            yield cur
            self._gate.reached.set()
            await asyncio.wait_for(self._gate.release.wait(), WAIT_S)


class NoTransactionDatabase:
    """MUTANT: the same interface with no transaction, so every statement commits by itself."""

    def __init__(self, inner: PostgresDatabase) -> None:
        self._inner = inner

    @asynccontextmanager
    async def tenant_tx(self, tenant_id: str) -> AsyncIterator[Any]:
        set_tenant = "SELECT set_config('app.tenant_id', %s, false)"
        async with self._inner.pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(set_tenant, (tenant_id,))
            try:
                yield cur
            finally:
                await cur.execute(set_tenant, ("",))


async def wait_until_lock_waiter(admin_url: str, waiters: int = 1) -> set[str]:
    """Block until `waiters` backends wait for a lock; returns the lock types waited for. This
    observes the server's own lock table, so no timing assumption decides an interleaving."""
    async with await psycopg.AsyncConnection.connect(admin_url, autocommit=True) as conn:
        async with asyncio.timeout(WAIT_S):
            while True:
                cursor = await conn.execute("SELECT locktype, pid FROM pg_locks WHERE NOT granted")
                rows = await cursor.fetchall()
                if len({row[1] for row in rows}) >= waiters:
                    return {row[0] for row in rows}
                await asyncio.sleep(0.01)


class PausedBeforeWrite:
    """A vector repository that waits at a gate before its write transaction begins. `reads`
    serves everything else (by default the writing repository itself)."""

    def __init__(self, inner: Any, gate: Gate, *, reads: Any = None) -> None:
        self._inner, self._gate, self._reads = inner, gate, reads or inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._reads, name)

    async def upsert_document(self, *args: Any, **kwargs: Any) -> int:
        self._gate.reached.set()
        await asyncio.wait_for(self._gate.release.wait(), WAIT_S)
        return await self._inner.upsert_document(*args, **kwargs)
