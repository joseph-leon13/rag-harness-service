"""Characterization of today's chunker: the ids and text hashes it produces, frozen as a golden.

The shared indexing pipeline must reproduce this file exactly with the default profile. Three
documents are built from the tiny fixture corpus (all prose records, all markdown tables, all CSV
records, each joined into one text) and chunked under the default settings and under two small sizes
that force several chunks. Per chunk it records the id the indexing path assigns
(`<doc_id>#<index:05d>`), the length and the sha256 of the text. A mismatch means chunking behavior
changed; if that is intended, regenerate with `build_snapshot()` and review the diff by hand.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

from rag_harness_service.pipelines.ingestion.chunking import chunk_text
from tests.fakes import make_settings

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
TINY = FIXTURES / "datasets" / "tiny" / "documents.jsonl"
GOLDEN_PATH = FIXTURES / "retrieval" / "chunk_baseline_golden.json"
SMALL = {"chunk_size": 300, "chunk_overlap": 50}
SMALLEST = {"chunk_size": 120, "chunk_overlap": 60}  # splits inside lines, so the overlap shows
DOCUMENTS = {"prose-all": "prose", "table-all": "table", "csv-all": "csv"}


def documents() -> dict[str, str]:
    rows = [json.loads(line) for line in TINY.read_text(encoding="utf-8").splitlines() if line]
    return {
        doc_id: "\n\n".join(row["text"] for row in rows if row["render"] == render)
        for doc_id, render in DOCUMENTS.items()
    }


def build_snapshot() -> dict[str, Any]:
    defaults = make_settings()
    configs = {
        "default": {"chunk_size": defaults.chunk_size, "chunk_overlap": defaults.chunk_overlap},
        "small": SMALL,
        "tiny": SMALLEST,
    }
    snapshot: dict[str, Any] = {"configs": configs, "documents": {}}
    for doc_id, text in documents().items():
        per_config = {}
        for name, config in configs.items():
            chunks = chunk_text(text, **config)
            per_config[name] = [
                {
                    "chunk_id": f"{doc_id}#{index:05d}",
                    "length": len(chunk),
                    "text_sha256": hashlib.sha256(chunk.encode("utf-8")).hexdigest(),
                }
                for index, chunk in enumerate(chunks)
            ]
        snapshot["documents"][doc_id] = {
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "chunks": per_config,
        }
    return snapshot


def load_golden() -> dict[str, Any]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def test_chunking_matches_the_committed_baseline() -> None:
    assert json.loads(json.dumps(build_snapshot())) == load_golden()


def test_the_baseline_covers_single_and_multi_chunk_documents() -> None:
    golden = load_golden()["documents"]

    assert set(golden) == set(DOCUMENTS)
    counts = [len(doc["chunks"]["small"]) for doc in golden.values()]
    assert min(counts) > 1, "the small configuration must force several chunks"
    assert all(doc["chunks"]["default"] for doc in golden.values())
    assert any(len(doc["chunks"]["default"]) == 1 for doc in golden.values())
