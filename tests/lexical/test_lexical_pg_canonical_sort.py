"""The Postgres lexical search makes the final order and cut in Python, whatever order SQL returns.

The SQL's last SELECT carries no ORDER BY (its row order depends on the join plan), so the Python
sort is the only thing that makes the result canonical: (-score, chunk_id, doc_id), then top_k.
"""

import asyncio
import random

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import LexicalTerm
from rag_harness_service.repositories.base import Bm25Params
from rag_harness_service.repositories.postgres import visible
from tests.authzhelpers import scope_for


def row(doc_id: str, chunk_id: str, score: float) -> dict:
    return {
        "doc_id": doc_id,
        "chunk_id": chunk_id,
        "text": "t",
        "embedding": [1.0, 0.0],
        "classification": "public",
        "department": None,
        "region": None,
        "tags": [],
        "metadata": {},
        "embedding_model": "m",
        "analyzer_version": "a1-x",
        "term_count": 1,
        "parent_id": None,
        "score": score,
        "dense_score": 0.5,
    }


class ShuffledCursor:
    """Returns the given rows in a fixed shuffled order, as an arbitrary join plan might."""

    def __init__(self, rows: list[dict]) -> None:
        self._rows = rows

    async def execute(self, sql: str, arguments: dict) -> None:
        return None

    async def fetchall(self) -> list[dict]:
        return self._rows


def search(rows: list[dict], top_k: int) -> list[tuple[str, str]]:
    hits = asyncio.run(
        visible.search_lexical(
            ShuffledCursor(rows),
            "t",
            [LexicalTerm(key="x", members=("x",))],
            analyzer_version="a1-x",
            embedding_model="m",
            query_embedding=[1.0, 0.0],
            scope=scope_for("t", Classification.PUBLIC),
            top_k=top_k,
            params=Bm25Params(k1=1.2, b=0.75),
        )
    )
    return [(hit.chunk.doc_id, hit.chunk.chunk_id) for hit in hits]


def test_rows_in_any_order_come_back_canonical_and_cut_at_top_k():
    canonical = [
        row("d9", "c0", 3.0),
        row("d1", "c1", 2.0),
        row("d2", "c1", 2.0),  # same score and chunk_id: doc_id breaks the tie
        row("d0", "c2", 2.0),
        row("d5", "c0", 1.0),
    ]
    shuffled = canonical[:]
    random.Random(7).shuffle(shuffled)
    assert shuffled != canonical

    expected = [(r["doc_id"], r["chunk_id"]) for r in canonical]
    assert search(shuffled, top_k=5) == expected
    assert search(list(reversed(canonical)), top_k=3) == expected[:3]
