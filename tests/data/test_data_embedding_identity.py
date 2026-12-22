"""embedding_identity: the one definition of the stored embedding model, used by ingestion,
retrieval and the stale-embedding log. Every spec field must move it, so a model or prompt swap
cannot silently mix vectors under one identity."""

import dataclasses
import hashlib
from pathlib import Path

import pytest

from rag_harness_service.core.resilience import BreakerRegistry
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.gateway.embeddings import EmbeddingSpec, embedding_identity
from rag_harness_service.harness.context import HarnessDeps
from rag_harness_service.harness.retrieval import retrieve_with_diagnostics
from rag_harness_service.harness.skills.loader import FileSkillLoader
from rag_harness_service.repositories.memory import (
    InMemoryBlobStore,
    InMemoryJobRepository,
    InMemoryVectorRepository,
)
from rag_harness_service.services.ingestion import IngestionService
from tests.authzhelpers import default_engine
from tests.fakes import FakeModelProvider, HashingEmbeddings, make_settings

SRC = Path(__file__).resolve().parents[2] / "src" / "rag_harness_service"
SPEC = EmbeddingSpec(alias="embed-titan-v2")


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def test_identity_is_the_alias_when_nothing_else_is_set():
    assert embedding_identity(SPEC) == "embed-titan-v2"
    assert embedding_identity(EmbeddingSpec(alias="embed")) == "embed"


def test_the_plan_examples_hold():
    qwen = EmbeddingSpec(alias="embed-qwen3-0.6b", dimensions=512, document_prefix="passage: ")

    assert embedding_identity(qwen) == f"embed-qwen3-0.6b|doc={digest('passage: ')}|dim=512"
    assert embedding_identity(dataclasses.replace(SPEC, dimensions=512)) == (
        "embed-titan-v2|dim=512"
    )
    assert embedding_identity(dataclasses.replace(SPEC, document_prefix="passage: ")) == (
        f"embed-titan-v2|doc={digest('passage: ')}"
    )


def test_the_exact_identity_strings_are_pinned():
    full = EmbeddingSpec(
        alias="embed-x",
        dimensions=512,
        query_prefix="query: ",
        document_prefix="passage: ",
    )
    query_only = EmbeddingSpec(alias="embed-x", query_prefix="query: ")

    # part order is doc, qry, dim: the stored identity must not change shape between releases
    assert embedding_identity(full) == (
        f"embed-x|doc={digest('passage: ')}|qry={digest('query: ')}|dim=512"
    )
    assert embedding_identity(query_only) == f"embed-x|qry={digest('query: ')}"
    assert digest("query: ") == hashlib.sha256(b"query: ").hexdigest()[:12]


def test_a_set_zero_dimension_is_still_part_of_the_identity():
    assert embedding_identity(dataclasses.replace(SPEC, dimensions=0)) == "embed-titan-v2|dim=0"


CHANGES = {
    "alias": {"alias": "embed-other"},
    "dimensions": {"dimensions": 512},
    "query_prefix": {"query_prefix": "Instruct: x\nQuery:"},
    "document_prefix": {"document_prefix": "passage: "},
}


@pytest.mark.parametrize("field", sorted(CHANGES))
def test_changing_each_field_changes_the_identity(field):
    changed = dataclasses.replace(SPEC, **CHANGES[field])

    assert embedding_identity(changed) != embedding_identity(SPEC)


def test_a_different_value_of_each_field_gives_a_different_identity():
    base = dataclasses.replace(
        SPEC, dimensions=256, query_prefix="query: ", document_prefix="passage: "
    )
    variants = [
        dataclasses.replace(base, alias="embed-other"),
        dataclasses.replace(base, dimensions=512),
        dataclasses.replace(base, query_prefix="q: "),
        dataclasses.replace(base, document_prefix="document: "),
    ]

    identities = {embedding_identity(spec) for spec in [base, *variants]}

    assert len(identities) == 5


def test_every_spec_field_is_covered_by_a_test_above():
    assert {field.name for field in dataclasses.fields(EmbeddingSpec)} == set(CHANGES)


async def test_ingestion_and_retrieval_agree_on_the_identity_so_the_chunk_is_found():
    provider = FakeModelProvider(embeddings=HashingEmbeddings(256))
    settings = make_settings(
        chunk_size=200,
        chunk_overlap=20,
        embedding_document_prefix="passage: ",
        embedding_query_prefix="query: ",
        embedding_dimensions=256,
    )
    jobs = InMemoryJobRepository()
    vectors = InMemoryVectorRepository(jobs=jobs)
    breakers = BreakerRegistry(failure_threshold=5, reset_timeout_s=30.0)
    service = IngestionService(
        policy=default_engine(),
        settings=settings,
        vectors=vectors,
        jobs=jobs,
        blobs=InMemoryBlobStore(),
        models=provider,
        breakers=breakers,
    )
    identity = Identity("tenant-a", "alice", Classification.INTERNAL)
    job = await service.submit(
        identity,
        filename="notes.txt",
        content=b"alpha beta gamma delta",
        classification=Classification.INTERNAL,
        doc_id=None,
    )
    await service.wait_idle()

    stored = (await vectors.get_document_unscoped("tenant-a", job.doc_id)).embedding_model
    assert stored == embedding_identity(settings.embedding_spec) != "embed"
    assert provider.embedding_dimensions == [256]  # `dimensions` reaches the provider when set

    deps = HarnessDeps(
        settings=settings,
        vectors=vectors,
        models=provider,
        breakers=breakers,
        skills=FileSkillLoader(),
        policy=default_engine(),
    )
    result = await retrieve_with_diagnostics(deps, identity, "alpha beta gamma delta", top_k=5)
    assert [c["doc_id"] for c in result.chunks] == [job.doc_id]
    assert result.stale_embedding_chunks == 0
    assert provider.embedding_dimensions == [256, 256]


@pytest.mark.parametrize(
    "later",
    [
        {"embedding_alias": "embed2"},
        {"embedding_query_prefix": "other: "},
        {"embedding_document_prefix": "other: "},
    ],
)
async def test_a_spec_change_after_ingestion_makes_the_chunks_stale_not_mixed(later):
    base = {
        "chunk_size": 200,
        "chunk_overlap": 20,
        "embedding_document_prefix": "passage: ",
        "embedding_query_prefix": "query: ",
        "embedding_dimensions": 256,
    }
    provider = FakeModelProvider(embeddings=HashingEmbeddings(256))
    jobs = InMemoryJobRepository()
    vectors = InMemoryVectorRepository(jobs=jobs)
    breakers = BreakerRegistry(failure_threshold=5, reset_timeout_s=30.0)
    identity = Identity("tenant-a", "alice", Classification.INTERNAL)
    service = IngestionService(
        policy=default_engine(),
        settings=make_settings(**base),
        vectors=vectors,
        jobs=jobs,
        blobs=InMemoryBlobStore(),
        models=provider,
        breakers=breakers,
    )
    await service.submit(
        identity,
        filename="notes.txt",
        content=b"alpha beta gamma delta",
        classification=Classification.INTERNAL,
        doc_id=None,
    )
    await service.wait_idle()

    deps = HarnessDeps(
        settings=make_settings(**{**base, **later}),
        vectors=vectors,
        models=provider,
        breakers=breakers,
        skills=FileSkillLoader(),
        policy=default_engine(),
    )
    result = await retrieve_with_diagnostics(deps, identity, "alpha beta gamma delta", top_k=5)

    assert result.chunks == []
    assert result.stale_embedding_chunks > 0


def files_calling_the_provider_embeddings(root: Path) -> list[str]:
    """Every file under `root` that asks a provider for an embedding model directly."""
    return [
        str(path.relative_to(root))
        for path in sorted(root.rglob("*.py"))
        if "models.embeddings(" in path.read_text(encoding="utf-8")
    ]


def test_the_provider_is_asked_for_embeddings_only_inside_gateway_embeddings():
    assert files_calling_the_provider_embeddings(SRC) == ["gateway/embeddings.py"]


def test_the_scan_sees_a_second_path_in_any_module(tmp_path):
    package = tmp_path / "services"
    package.mkdir()
    (tmp_path / "gateway").mkdir()
    (tmp_path / "gateway" / "embeddings.py").write_text("x = models.embeddings(a)\n")
    (package / "rogue.py").write_text("vectors = self._deps.models.embeddings(alias)\n")

    assert files_calling_the_provider_embeddings(tmp_path) == [
        "gateway/embeddings.py",
        "services/rogue.py",
    ]


@pytest.mark.parametrize(
    "filename", ["retrieval/stages/query.py", "harness/agents.py", "services/ingestion.py"]
)
def test_the_three_call_sites_use_embedding_identity(filename):
    assert "embedding_identity(" in (SRC / filename).read_text(encoding="utf-8")
