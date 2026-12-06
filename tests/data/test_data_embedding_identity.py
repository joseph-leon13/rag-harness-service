"""embedding_identity: the one definition of the stored embedding model, used by ingestion,
retrieval and the stale-embedding log."""

import dataclasses
import hashlib
from pathlib import Path

import pytest

from rag_harness_service.core.config import AwsPartition, GatewayBackend
from rag_harness_service.core.resilience import BreakerRegistry
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.gateway.embeddings import embedding_identity
from rag_harness_service.gateway.types import ModelKind, ModelRoute
from rag_harness_service.harness.context import HarnessDeps
from rag_harness_service.harness.retrieval import retrieve_with_diagnostics
from rag_harness_service.harness.skills.loader import FileSkillLoader
from rag_harness_service.repositories.memory import InMemoryJobRepository, InMemoryVectorRepository
from rag_harness_service.services.ingestion import IngestionService
from tests.fakes import FakeModelProvider, HashingEmbeddings, make_settings

SRC = Path(__file__).resolve().parents[2] / "src" / "rag_harness_service"
ROUTE = ModelRoute(
    alias="embed",
    kind=ModelKind.EMBEDDING,
    model_id="vendor/model",
    backend=GatewayBackend.LITELLM,
    partition=AwsPartition.COMMERCIAL,
)


def test_identity_is_the_model_id_when_nothing_changes_the_stored_vectors():
    assert embedding_identity(ROUTE) == "vendor/model"
    # the query prefix never touches stored vectors, so it must not move the identity
    assert embedding_identity(dataclasses.replace(ROUTE, query_prefix="Instruct: x\nQuery:")) == (
        "vendor/model"
    )
    assert embedding_identity(dataclasses.replace(ROUTE, base_url="http://127.0.0.1:1/v1")) == (
        "vendor/model"
    )


def test_a_document_prefix_and_a_dimension_each_change_the_identity():
    prefixed = embedding_identity(dataclasses.replace(ROUTE, document_prefix="passage: "))
    sized = embedding_identity(dataclasses.replace(ROUTE, dimensions=512))
    both = embedding_identity(
        dataclasses.replace(ROUTE, document_prefix="passage: ", dimensions=512)
    )

    digest = hashlib.sha256(b"passage: ").hexdigest()[:12]
    assert prefixed == f"vendor/model|doc={digest}"
    assert sized == "vendor/model|dim=512"
    assert both == f"vendor/model|doc={digest}|dim=512"
    assert len({prefixed, sized, both, "vendor/model"}) == 4


def test_different_prefixes_and_dimensions_give_different_identities():
    a = embedding_identity(dataclasses.replace(ROUTE, document_prefix="passage: "))
    b = embedding_identity(dataclasses.replace(ROUTE, document_prefix="document: "))

    assert a != b
    assert embedding_identity(dataclasses.replace(ROUTE, dimensions=256)) != embedding_identity(
        dataclasses.replace(ROUTE, dimensions=512)
    )
    assert embedding_identity(dataclasses.replace(ROUTE, dimensions=0)) == "vendor/model|dim=0"


class PrefixedProvider(FakeModelProvider):
    """A provider whose embedding route carries a document prefix and a dimension."""

    def resolve(self, alias, kind):
        route = super().resolve(alias, kind)
        if kind is ModelKind.EMBEDDING:
            return dataclasses.replace(route, document_prefix="passage: ", dimensions=256)
        return route


async def test_ingestion_and_retrieval_agree_on_the_identity_so_the_chunk_is_found():
    provider = PrefixedProvider(embeddings=HashingEmbeddings(256))
    settings = make_settings(chunk_size=200, chunk_overlap=20)
    vectors = InMemoryVectorRepository()
    breakers = BreakerRegistry(failure_threshold=5, reset_timeout_s=30.0)
    service = IngestionService(
        settings=settings,
        vectors=vectors,
        jobs=InMemoryJobRepository(),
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

    stored = (await vectors.get_document("tenant-a", job.doc_id)).embedding_model
    expected = embedding_identity(provider.resolve("embed", ModelKind.EMBEDDING))
    assert stored == expected != "fake/embed"

    deps = HarnessDeps(
        settings=settings,
        vectors=vectors,
        models=provider,
        breakers=breakers,
        skills=FileSkillLoader(),
    )
    result = await retrieve_with_diagnostics(deps, identity, "alpha beta gamma delta", top_k=5)
    assert [c["doc_id"] for c in result.chunks] == [job.doc_id]
    assert result.stale_embedding_chunks == 0


def test_no_call_site_reads_model_id_of_an_embedding_route_directly():
    offenders = []
    for path in sorted(SRC.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "ModelKind.EMBEDDING" in text and ".model_id" in text:
            offenders.append(str(path.relative_to(SRC)))

    # gateway/ builds and resolves routes; every other caller must use embedding_identity(route)
    assert [o for o in offenders if not o.startswith("gateway/")] == []


@pytest.mark.parametrize(
    "filename", ["harness/retrieval.py", "harness/agents.py", "services/ingestion.py"]
)
def test_the_three_call_sites_import_embedding_identity(filename):
    assert "embedding_identity(" in (SRC / filename).read_text(encoding="utf-8")
