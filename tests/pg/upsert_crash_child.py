"""The process that test_pg_upsert_crash kills: a real upsert, stopped inside its transaction.

argv: VERSION STOP_POINT [no-transaction|-] [JOB_ID]. The database URL arrives on stdin (never in
argv, which other users can list). At the stop point it prints what its own transaction sees,
then blocks until it is killed. If the parent dies first, stdin closes and the child exits without
committing."""

import asyncio
import json
import os
import sys
from typing import Any

from rag_harness_service.repositories.postgres import lexical, vector
from rag_harness_service.repositories.postgres.database import PostgresDatabase
from rag_harness_service.repositories.postgres.vector import PostgresVectorRepository
from tests.pg.ingest_helpers import NoTransactionDatabase, upsert

_SEEN_SQL = """
SELECT (SELECT count(*) FROM rag.documents) AS documents,
       (SELECT count(*) FROM rag.chunks WHERE text LIKE %(mark)s) AS chunks,
       (SELECT count(*) FROM rag.chunk_parents WHERE text LIKE %(mark)s) AS parents,
       (SELECT count(*) FROM rag.chunk_terms) AS terms,
       (SELECT count(*) FROM rag.chunk_identifiers) AS identifiers
"""


async def main(version: int, stop_at: str, mutant: str = "-", job_id: str | None = None) -> None:
    db = PostgresDatabase(sys.stdin.readline().strip(), max_size=2)
    await db.open()
    write_postings = lexical.insert_index_rows

    async def stop(cur: Any) -> None:
        await cur.execute(_SEEN_SQL, {"mark": f"%version{version}%"})
        print(json.dumps(await cur.fetchone()), flush=True)
        await asyncio.to_thread(sys.stdin.read)
        os._exit(3)

    async def stopping(cur: Any, *args: Any) -> None:
        if stop_at == "before-postings":
            await stop(cur)
        await write_postings(cur, *args)
        if stop_at != "after-completion":
            await stop(cur)

    complete = vector.complete_active_job

    async def completing(cur: Any, *args: Any) -> None:
        await complete(cur, *args)
        if stop_at == "after-completion":
            await stop(cur)

    lexical.insert_index_rows = stopping
    vector.complete_active_job = completing
    database: Any = NoTransactionDatabase(db) if mutant == "no-transaction" else db
    await upsert(PostgresVectorRepository(database), version, job_id=job_id)


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]), *sys.argv[2:]))
