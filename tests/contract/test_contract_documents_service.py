"""DocumentService + the ingest replace policy against BOTH vector backends: ownership, clearance,
declassification, no existence oracle, and search honoring the current classification."""

import pytest

from rag_harness_service.authz.predicate import DocAttributes
from rag_harness_service.core.exceptions import (
    ClearanceExceededError,
    ConflictError,
    DeclassificationForbiddenError,
    DocumentNotFoundError,
    DocumentOwnershipError,
)
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.models.domain import ChunkRecord
from rag_harness_service.services import document_policy
from rag_harness_service.services.documents import DocumentService
from tests.authzhelpers import default_engine, readable_classifications, scope_allowing

INTERNAL, CONFIDENTIAL, RESTRICTED = (
    Classification.INTERNAL,
    Classification.CONFIDENTIAL,
    Classification.RESTRICTED,
)
OWNER = Identity("tenant-a", "owner", CONFIDENTIAL)
READER = Identity("tenant-a", "reader", CONFIDENTIAL)
LOW = Identity("tenant-a", "low", INTERNAL)
ADMIN = Identity("tenant-a", "boss", RESTRICTED, frozenset({"admin"}))
LOW_ADMIN = Identity("tenant-a", "lowboss", INTERNAL, frozenset({"admin"}))
STRANGER = Identity("tenant-b", "owner", CONFIDENTIAL)  # same user id, other tenant
MODEL = "fake/embed"
VECTOR = (1.0, 0.0, 0.0)


async def seed(vectors, classification=INTERNAL, *, owner="owner", doc_id="doc-1", chunks=2):
    await vectors.upsert_document(
        "tenant-a",
        doc_id,
        [
            ChunkRecord(
                tenant_id="tenant-a",
                doc_id=doc_id,
                chunk_id=f"{doc_id}#{i:05d}",
                text=f"text {i}",
                embedding=VECTOR,
                classification=classification,
                embedding_model=MODEL,
            )
            for i in range(chunks)
        ],
        owner_user_id=owner,
        source_name="d.txt",
        guard=None,
    )


def service(repos) -> DocumentService:
    return DocumentService(vectors=repos.vectors, policy=default_engine())


async def search_as(repos, identity) -> list[str]:
    hits = await repos.vectors.search(
        identity.tenant_id,
        VECTOR,
        embedding_model=MODEL,
        scope=scope_allowing(identity.tenant_id, readable_classifications(identity)),
        top_k=10,
    )
    return [hit.chunk.chunk_id for hit in hits]


# --- get -----------------------------------------------------------------------------------


async def test_get_returns_the_document_row_for_any_reader(repos):
    await seed(repos.vectors, INTERNAL)

    info = await service(repos).get(READER, "doc-1")

    assert info.owner_user_id == "owner"
    assert info.classification is INTERNAL
    assert info.chunk_count == 2


@pytest.mark.parametrize("who", [LOW, STRANGER])
async def test_get_unreadable_or_cross_tenant_is_not_found(repos, who):
    await seed(repos.vectors, RESTRICTED)
    with pytest.raises(DocumentNotFoundError):
        await service(repos).get(who, "doc-1")


async def test_get_absent_and_unreadable_raise_the_same_error(repos):
    await seed(repos.vectors, RESTRICTED)
    with pytest.raises(DocumentNotFoundError) as hidden:
        await service(repos).get(LOW, "doc-1")
    with pytest.raises(DocumentNotFoundError) as absent:
        await service(repos).get(LOW, "doc-2")
    assert hidden.value.message == absent.value.message
    assert hidden.value.http_status == absent.value.http_status == 404


# --- delete --------------------------------------------------------------------------------


async def test_owner_delete_removes_all_chunks(repos):
    await seed(repos.vectors)

    assert await service(repos).delete(OWNER, "doc-1") == 2

    assert await repos.vectors.count("tenant-a") == 0
    assert await repos.vectors.get_document_unscoped("tenant-a", "doc-1") is None
    with pytest.raises(DocumentNotFoundError):
        await service(repos).delete(OWNER, "doc-1")


async def test_non_owner_delete_is_refused_and_leaves_the_document(repos):
    await seed(repos.vectors)
    with pytest.raises(DocumentOwnershipError):
        await service(repos).delete(READER, "doc-1")
    assert await repos.vectors.count("tenant-a") == 2


async def test_admin_delete_of_another_users_document(repos):
    await seed(repos.vectors)
    assert await service(repos).delete(ADMIN, "doc-1") == 2


async def test_unreadable_delete_is_not_found_not_forbidden_even_for_the_owner_id(repos):
    await seed(repos.vectors, RESTRICTED, owner="low")
    with pytest.raises(DocumentNotFoundError):
        await service(repos).delete(LOW, "doc-1")  # owner by id, but cannot read
    with pytest.raises(DocumentNotFoundError):
        await service(repos).delete(LOW_ADMIN, "doc-1")  # admin role does not beat clearance
    assert await repos.vectors.count("tenant-a") == 2


async def test_cross_tenant_delete_touches_nothing(repos):
    await seed(repos.vectors)
    with pytest.raises(DocumentNotFoundError):
        await service(repos).delete(STRANGER, "doc-1")
    assert await repos.vectors.count("tenant-a") == 2


# --- reclassify ----------------------------------------------------------------------------


async def test_raise_applies_to_search_immediately(repos):
    await seed(repos.vectors, INTERNAL)
    assert await search_as(repos, LOW) != []

    info = await service(repos).reclassify(OWNER, "doc-1", CONFIDENTIAL)

    assert info.classification is CONFIDENTIAL
    assert await search_as(repos, LOW) == []
    assert len(await search_as(repos, READER)) == 2
    hits = await repos.vectors.search(
        "tenant-a",
        VECTOR,
        embedding_model=MODEL,
        scope=scope_allowing("tenant-a", frozenset(Classification)),
        top_k=10,
    )
    assert {hit.chunk.classification for hit in hits} == {CONFIDENTIAL}


async def test_admin_lowering_applies_to_search_immediately(repos):
    await seed(repos.vectors, RESTRICTED, owner="owner")
    assert await search_as(repos, LOW) == []

    await service(repos).reclassify(ADMIN, "doc-1", INTERNAL)

    assert len(await search_as(repos, LOW)) == 2


async def test_non_admin_lowering_is_refused_and_nothing_changes(repos):
    await seed(repos.vectors, CONFIDENTIAL)
    with pytest.raises(DeclassificationForbiddenError):
        await service(repos).reclassify(OWNER, "doc-1", INTERNAL)
    assert (
        await repos.vectors.get_document_unscoped("tenant-a", "doc-1")
    ).classification is CONFIDENTIAL
    assert await search_as(repos, LOW) == []


async def test_non_owner_reclassify_is_refused(repos):
    await seed(repos.vectors, INTERNAL)
    with pytest.raises(DocumentOwnershipError):
        await service(repos).reclassify(READER, "doc-1", CONFIDENTIAL)
    assert (
        await repos.vectors.get_document_unscoped("tenant-a", "doc-1")
    ).classification is INTERNAL


async def test_reclassify_above_clearance_is_refused(repos):
    await seed(repos.vectors, INTERNAL)
    with pytest.raises(ClearanceExceededError):
        await service(repos).reclassify(OWNER, "doc-1", RESTRICTED)


async def test_reclassify_unreadable_absent_and_cross_tenant_are_not_found(repos):
    await seed(repos.vectors, RESTRICTED)
    for who, doc_id in ((LOW, "doc-1"), (OWNER, "nope"), (STRANGER, "doc-1")):
        with pytest.raises(DocumentNotFoundError):
            await service(repos).reclassify(who, doc_id, INTERNAL)
    assert (
        await repos.vectors.get_document_unscoped("tenant-a", "doc-1")
    ).classification is RESTRICTED


# --- replace guard on the real repository (what ingestion passes to upsert_document) -------


def replace_guard(identity, new):
    return lambda existing: document_policy.check_replace(
        default_engine(), identity, existing, DocAttributes(new)
    )


async def replace(repos, identity, new, *, doc_id="doc-1"):
    await repos.vectors.upsert_document(
        "tenant-a",
        doc_id,
        [
            ChunkRecord(
                tenant_id="tenant-a",
                doc_id=doc_id,
                chunk_id=f"{doc_id}#00000",
                text="replaced",
                embedding=VECTOR,
                classification=new,
                embedding_model=MODEL,
            )
        ],
        owner_user_id=identity.user_id,
        source_name="new.txt",
        guard=replace_guard(identity, new),
    )


async def test_replace_by_non_owner_is_refused_atomically(repos):
    await seed(repos.vectors)
    with pytest.raises(DocumentOwnershipError):
        await replace(repos, READER, INTERNAL)
    info = await repos.vectors.get_document_unscoped("tenant-a", "doc-1")
    assert (info.owner_user_id, info.chunk_count) == ("owner", 2)


async def test_replace_by_owner_keeps_ownership_and_admin_replace_does_not_steal_it(repos):
    await seed(repos.vectors)
    await replace(repos, OWNER, CONFIDENTIAL)
    await replace(repos, ADMIN, CONFIDENTIAL)
    info = await repos.vectors.get_document_unscoped("tenant-a", "doc-1")
    assert (info.owner_user_id, info.chunk_count) == ("owner", 1)


async def test_replace_of_unreadable_is_a_conflict_that_reveals_nothing(repos):
    await seed(repos.vectors, RESTRICTED)
    with pytest.raises(ConflictError) as raised:
        await replace(repos, LOW, INTERNAL)
    assert "restricted" not in str(raised.value).lower()


async def test_replace_declassification_needs_admin(repos):
    await seed(repos.vectors, CONFIDENTIAL)
    with pytest.raises(DeclassificationForbiddenError):
        await replace(repos, OWNER, INTERNAL)
    await replace(repos, ADMIN, INTERNAL)
    assert (
        await repos.vectors.get_document_unscoped("tenant-a", "doc-1")
    ).classification is INTERNAL
