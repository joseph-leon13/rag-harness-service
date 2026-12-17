"""Characterization of the dense-only retrieval path: what it returns today, frozen as a golden.

The staged retrieval pipeline must reproduce this file exactly with its default configuration. The
golden was generated from `retrieve_with_diagnostics` BEFORE any retrieval code changed: memory
backend, 256-dimension hashing embeddings, the tiny fixture corpus as three tenants with mixed
classifications, the fixture's lifecycle events applied (deletions and reclassifications), twenty
questions, top_k 5 and 50. The third tenant is the first one's documents with every classification
moved one level up, plus one document embedded by another model so its stale count is non-zero.

Per (question, top_k) it records the chunk ids, doc ids, scores rounded to 12 places, the sha256 of
the redacted text and the stale-embedding count. A mismatch means retrieval behavior changed; if
that is intended, regenerate with `build_snapshot()` and review the diff by hand.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

from rag_harness_service.core.resilience import BreakerRegistry
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.gateway.embeddings import embedding_identity
from rag_harness_service.harness.context import HarnessDeps
from rag_harness_service.harness.retrieval import retrieve_with_diagnostics
from rag_harness_service.harness.skills.loader import FileSkillLoader
from rag_harness_service.pipelines.ingestion.indexing import index_document
from rag_harness_service.repositories.memory import InMemoryVectorRepository
from tests.authzhelpers import default_engine
from tests.fakes import FakeModelProvider, HashingEmbeddings, make_settings

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
TINY = FIXTURES / "datasets" / "tiny"
GOLDEN_PATH = FIXTURES / "retrieval" / "baseline_golden.json"
TOP_KS = (5, 50)
THIRD_TENANT = "gamma"
STALE_MODEL = "another-embedding-model"
ORDER = ("public", "internal", "confidential", "restricted")
EXTRA_QUESTIONS = (  # (tenant, clearance, text): the third tenant, at two levels, plus a miss
    (THIRD_TENANT, "restricted", "What is the unit price of E1109 forged press?"),
    (THIRD_TENANT, "public", "zzqq nonexistent wording xyzzy"),
)


def read_jsonl(name: str) -> list[dict[str, Any]]:
    lines = (TINY / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def raise_one_level(classification: str) -> str:
    return ORDER[min(ORDER.index(classification) + 1, len(ORDER) - 1)]


def corpus() -> list[dict[str, str]]:
    """(tenant, doc_id, classification, text, model) for the three tenants."""
    rows = []
    for doc in read_jsonl("documents.jsonl"):
        rows.append(
            {
                "tenant": doc["tenant_key"],
                "doc_id": doc["doc_id"],
                "classification": doc["classification"],
                "text": doc["text"],
                "owner": doc["owner"],
            }
        )
        if doc["tenant_key"] == "alpha":
            rows.append(
                {
                    "tenant": THIRD_TENANT,
                    "doc_id": doc["doc_id"].replace("alpha-", f"{THIRD_TENANT}-", 1),
                    "classification": raise_one_level(doc["classification"]),
                    "text": doc["text"],
                    "owner": doc["owner"],
                }
            )
    return rows


def questions() -> list[tuple[str, str, str]]:
    asked = [
        (q["asker"]["tenant_key"], q["asker"]["clearance"], q["text"])
        for q in read_jsonl("questions.jsonl")
    ]
    return asked + list(EXTRA_QUESTIONS)


async def build_snapshot() -> dict[str, Any]:
    settings = make_settings()
    provider = FakeModelProvider(embeddings=HashingEmbeddings(256))
    vectors = InMemoryVectorRepository()
    identity_model = embedding_identity(settings.embedding_spec)
    stale_marked = False
    for row in corpus():
        model = identity_model
        if row["tenant"] == THIRD_TENANT and not stale_marked:
            model, stale_marked = STALE_MODEL, True  # one readable-but-stale document
        await index_document(
            settings=settings,
            models=provider,
            vectors=vectors,
            tenant_id=row["tenant"],
            doc_id=row["doc_id"],
            text=row["text"],
            source_name=f"{row['doc_id']}.txt",
            classification=Classification(row["classification"]),
            owner_user_id=row["owner"],
            metadata={},
            embedding_model=model,
        )
    for event in sorted(read_jsonl("lifecycle.jsonl"), key=lambda e: e["seq"]):
        if event["action"] == "delete":
            await vectors.delete_document(event["tenant_key"], event["doc_id"])
        else:
            await vectors.reclassify_document(
                event["tenant_key"], event["doc_id"], Classification(event["classification"])
            )
    deps = HarnessDeps(
        settings=settings,
        vectors=vectors,
        models=provider,
        breakers=BreakerRegistry(
            failure_threshold=settings.breaker_failure_threshold,
            reset_timeout_s=settings.breaker_reset_seconds,
        ),
        skills=FileSkillLoader(),
        policy=default_engine(),
    )
    runs = []
    for tenant, clearance, text in questions():
        identity = Identity(tenant_id=tenant, user_id="golden", clearance=Classification(clearance))
        for top_k in TOP_KS:
            result = await retrieve_with_diagnostics(deps, identity, text, top_k=top_k)
            runs.append(
                {
                    "tenant": tenant,
                    "clearance": clearance,
                    "question": text,
                    "top_k": top_k,
                    "chunk_ids": [chunk["chunk_id"] for chunk in result.chunks],
                    "doc_ids": [chunk["doc_id"] for chunk in result.chunks],
                    "scores": [round(chunk["score"], 12) for chunk in result.chunks],
                    "text_sha256": [
                        hashlib.sha256(chunk["text"].encode("utf-8")).hexdigest()
                        for chunk in result.chunks
                    ],
                    "stale_embedding_chunks": result.stale_embedding_chunks,
                }
            )
    return {"embedding_dim": 256, "top_ks": list(TOP_KS), "runs": runs}


def load_golden() -> dict[str, Any]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


async def test_dense_retrieval_matches_the_committed_baseline() -> None:
    expected = load_golden()
    actual = json.loads(json.dumps(await build_snapshot()))

    assert len(actual["runs"]) == len(expected["runs"]) == 20 * len(TOP_KS)
    for want, got in zip(expected["runs"], actual["runs"], strict=True):
        assert got == want, f"retrieval changed for {want['question']!r} at top_k={want['top_k']}"


def test_the_baseline_exercises_hits_misses_hidden_documents_and_stale_chunks() -> None:
    runs = load_golden()["runs"]

    assert any(run["chunk_ids"] for run in runs)
    assert any(not run["chunk_ids"] for run in runs), "no question retrieves nothing"
    assert any(run["stale_embedding_chunks"] > 0 for run in runs)
    assert {run["tenant"] for run in runs} == {"alpha", "beta", THIRD_TENANT}
    hidden = {
        (q["asker"]["tenant_key"], q["text"]): set(q["hidden_doc_ids"])
        for q in read_jsonl("questions.jsonl")
        if q["hidden_doc_ids"]
    }
    assert hidden, "the fixture has no question whose answer is hidden from the asker"
    for run in runs:
        assert not set(run["doc_ids"]) & hidden.get((run["tenant"], run["question"]), set())
