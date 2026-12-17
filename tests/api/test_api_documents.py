"""Document routes over HTTP: ownership, clearance, no existence oracle, reclassify-then-search,
delete, and the per-tenant ingest cap."""

import asyncio
import uuid

import pytest
from httpx import AsyncClient

from tests.api.apihelpers import ApiRig
from tests.api.conftest import RigFactory
from tests.data.test_data_ingestion_service import BlockingEmbeddings
from tests.fakes import FakeModelProvider, auth_header

DOCS = "/api/v1/rag/documents"
QUERY = "/api/v1/rag/query"
CONTENT = b"the retention policy keeps invoices for seven years"
QUESTION = "how long does the retention policy keep invoices"

ALICE = auth_header(user_id="alice")
DAVE = auth_header(user_id="dave")
ADMIN = auth_header(user_id="boss", roles=["admin"], clearance="restricted")
CAROL_RESTRICTED = auth_header(user_id="carol", clearance="restricted")
OTHER_TENANT = auth_header(tenant_id="tenant-b", user_id="alice")


async def seed(rig: ApiRig, headers=ALICE, classification="internal", content=CONTENT) -> str:
    response = await rig.ingest(content, headers=headers, classification=classification)
    assert response.status_code == 202, response.text
    return response.json()["doc_id"]


async def retrieved(rig: ApiRig, headers) -> list[str]:
    response = await rig.client.post(
        QUERY, headers=headers, json={"question": QUESTION, "thread_id": uuid.uuid4().hex}
    )
    assert response.status_code == 200, response.text
    return response.json()["retrieved_doc_ids"]


def error_shape(response) -> tuple[int, str, str]:
    body = response.json()["error"]
    return response.status_code, body["code"], body["message"]


# --- authentication ----------------------------------------------------------------------


@pytest.mark.parametrize("method", ["get", "patch", "delete"])
async def test_every_route_is_401_without_a_token(rig: ApiRig, method: str) -> None:
    doc_id = await seed(rig)
    kwargs = {"json": {"classification": "public"}} if method == "patch" else {}

    response = await getattr(rig.client, method)(f"{DOCS}/{doc_id}", **kwargs)

    assert response.status_code == 401
    assert await rig.container.vectors.count("tenant-a") > 0


async def test_garbage_token_is_401(rig: ApiRig) -> None:
    response = await rig.client.get(f"{DOCS}/x", headers={"Authorization": "Bearer nope"})
    assert response.status_code == 401


# --- GET ---------------------------------------------------------------------------------


async def test_get_returns_the_document_without_any_owner_id(rig: ApiRig) -> None:
    doc_id = await seed(rig)

    mine = await rig.client.get(f"{DOCS}/{doc_id}", headers=ALICE)
    theirs = await rig.client.get(f"{DOCS}/{doc_id}", headers=DAVE)

    assert mine.status_code == theirs.status_code == 200
    body = mine.json()
    assert set(body) == {
        "doc_id",
        "source_name",
        "classification",
        "department",
        "region",
        "tags",
        "chunk_count",
        "embedding_model",
        "created_at",
        "updated_at",
        "owned_by_caller",
    }
    assert body["doc_id"] == doc_id
    assert body["classification"] == "internal"
    assert body["owned_by_caller"] is True
    assert theirs.json()["owned_by_caller"] is False
    assert "alice" not in theirs.text and "dave" not in mine.text


async def test_get_missing_is_404(rig: ApiRig) -> None:
    response = await rig.client.get(f"{DOCS}/nope", headers=ALICE)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"


async def test_unreadable_is_indistinguishable_from_missing(rig: ApiRig) -> None:
    doc_id = await seed(rig, CAROL_RESTRICTED, "restricted")

    hidden = await rig.client.get(f"{DOCS}/{doc_id}", headers=ALICE)
    missing = await rig.client.get(f"{DOCS}/{doc_id}-x", headers=ALICE)

    assert error_shape(hidden) == error_shape(missing)
    assert hidden.json()["error"]["details"] == {"doc_id": doc_id}
    assert "restricted" not in hidden.text.lower()


async def test_cross_tenant_get_is_404(rig: ApiRig) -> None:
    doc_id = await seed(rig)

    response = await rig.client.get(f"{DOCS}/{doc_id}", headers=OTHER_TENANT)

    assert response.status_code == 404


async def test_malformed_doc_id_is_422(rig: ApiRig) -> None:
    response = await rig.client.get(f"{DOCS}/bad id", headers=ALICE)
    assert response.status_code == 422


# --- DELETE ------------------------------------------------------------------------------


async def test_owner_delete_is_204_and_removes_every_chunk(rig: ApiRig) -> None:
    doc_id = await seed(rig)
    assert await rig.container.vectors.count("tenant-a") > 0

    response = await rig.client.delete(f"{DOCS}/{doc_id}", headers=ALICE)

    assert response.status_code == 204
    assert response.content == b""
    assert await rig.container.vectors.count("tenant-a") == 0
    assert (await rig.client.get(f"{DOCS}/{doc_id}", headers=ALICE)).status_code == 404
    assert (await rig.client.delete(f"{DOCS}/{doc_id}", headers=ALICE)).status_code == 404


async def test_non_owner_delete_is_403_and_deletes_nothing(rig: ApiRig) -> None:
    doc_id = await seed(rig)
    before = await rig.container.vectors.count("tenant-a")

    response = await rig.client.delete(f"{DOCS}/{doc_id}", headers=DAVE)

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "DOCUMENT_OWNER_REQUIRED"
    assert await rig.container.vectors.count("tenant-a") == before


async def test_admin_may_delete_anyones_document(rig: ApiRig) -> None:
    doc_id = await seed(rig)

    response = await rig.client.delete(f"{DOCS}/{doc_id}", headers=ADMIN)

    assert response.status_code == 204
    assert await rig.container.vectors.count("tenant-a") == 0


async def test_delete_of_unreadable_is_404_even_for_a_would_be_non_owner(rig: ApiRig) -> None:
    doc_id = await seed(rig, CAROL_RESTRICTED, "restricted")
    before = await rig.container.vectors.count("tenant-a")

    hidden = await rig.client.delete(f"{DOCS}/{doc_id}", headers=ALICE)
    missing = await rig.client.delete(f"{DOCS}/{doc_id}-x", headers=ALICE)

    assert error_shape(hidden) == error_shape(missing)
    assert hidden.status_code == 404
    assert await rig.container.vectors.count("tenant-a") == before


async def test_cross_tenant_delete_is_404_and_leaves_the_document(rig: ApiRig) -> None:
    doc_id = await seed(rig)
    before = await rig.container.vectors.count("tenant-a")

    response = await rig.client.delete(f"{DOCS}/{doc_id}", headers=OTHER_TENANT)

    assert response.status_code == 404
    assert await rig.container.vectors.count("tenant-a") == before


async def test_deleted_document_is_no_longer_retrieved(rig: ApiRig) -> None:
    doc_id = await seed(rig)
    assert doc_id in await retrieved(rig, ALICE)

    await rig.client.delete(f"{DOCS}/{doc_id}", headers=ALICE)

    assert await retrieved(rig, ALICE) == []


# --- PATCH (reclassify) ------------------------------------------------------------------


async def test_owner_may_raise_classification_and_lower_clearance_no_longer_retrieves(
    rig: ApiRig,
) -> None:
    doc_id = await seed(rig, classification="internal")
    low_reader = auth_header(user_id="reader", clearance="internal")
    assert doc_id in await retrieved(rig, low_reader)
    owner = auth_header(user_id="alice", clearance="confidential")
    # re-own under the higher-clearance token: same user id, same document
    patched = await rig.client.patch(
        f"{DOCS}/{doc_id}", headers=owner, json={"classification": "confidential"}
    )

    assert patched.status_code == 200
    assert patched.json()["classification"] == "confidential"
    assert patched.json()["owned_by_caller"] is True
    assert await retrieved(rig, low_reader) == []
    assert (await rig.client.get(f"{DOCS}/{doc_id}", headers=low_reader)).status_code == 404
    assert doc_id in await retrieved(rig, owner)


async def test_admin_lowering_makes_the_document_retrievable_immediately(rig: ApiRig) -> None:
    doc_id = await seed(rig, CAROL_RESTRICTED, "restricted")
    assert await retrieved(rig, ALICE) == []

    patched = await rig.client.patch(
        f"{DOCS}/{doc_id}", headers=ADMIN, json={"classification": "internal"}
    )

    assert patched.status_code == 200
    assert patched.json()["owned_by_caller"] is False
    assert doc_id in await retrieved(rig, ALICE)


async def test_non_admin_owner_lowering_is_403_and_nothing_changes(rig: ApiRig) -> None:
    owner = auth_header(user_id="carol", clearance="restricted")
    doc_id = await seed(rig, owner, "restricted")

    response = await rig.client.patch(
        f"{DOCS}/{doc_id}", headers=owner, json={"classification": "public"}
    )

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "DECLASSIFICATION_FORBIDDEN"
    info = await rig.container.vectors.get_document_unscoped("tenant-a", doc_id)
    assert info.classification.value == "restricted"
    assert await retrieved(rig, ALICE) == []


async def test_non_owner_reclassify_is_403(rig: ApiRig) -> None:
    doc_id = await seed(rig)

    response = await rig.client.patch(
        f"{DOCS}/{doc_id}", headers=DAVE, json={"classification": "confidential"}
    )

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "DOCUMENT_OWNER_REQUIRED"
    info = await rig.container.vectors.get_document_unscoped("tenant-a", doc_id)
    assert info.classification.value == "internal"


async def test_reclassify_above_clearance_is_403(rig: ApiRig) -> None:
    doc_id = await seed(rig)

    response = await rig.client.patch(
        f"{DOCS}/{doc_id}", headers=ALICE, json={"classification": "restricted"}
    )

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "CLASSIFICATION_EXCEEDS_CLEARANCE"


async def test_reclassify_of_unreadable_or_missing_is_the_same_404(rig: ApiRig) -> None:
    doc_id = await seed(rig, CAROL_RESTRICTED, "restricted")

    hidden = await rig.client.patch(
        f"{DOCS}/{doc_id}", headers=ALICE, json={"classification": "public"}
    )
    missing = await rig.client.patch(
        f"{DOCS}/{doc_id}-x", headers=ALICE, json={"classification": "public"}
    )

    assert hidden.status_code == 404
    assert error_shape(hidden) == error_shape(missing)
    info = await rig.container.vectors.get_document_unscoped("tenant-a", doc_id)
    assert info.classification.value == "restricted"


async def test_cross_tenant_reclassify_is_404(rig: ApiRig) -> None:
    doc_id = await seed(rig)

    response = await rig.client.patch(
        f"{DOCS}/{doc_id}", headers=OTHER_TENANT, json={"classification": "public"}
    )

    assert response.status_code == 404
    info = await rig.container.vectors.get_document_unscoped("tenant-a", doc_id)
    assert info.classification.value == "internal"


@pytest.mark.parametrize(
    "body", [{}, {"classification": "top-secret"}, {"classification": "public", "owner": "me"}]
)
async def test_invalid_reclassify_bodies_are_422(rig: ApiRig, body: dict) -> None:
    doc_id = await seed(rig)

    response = await rig.client.patch(f"{DOCS}/{doc_id}", headers=ALICE, json=body)

    assert response.status_code == 422
    info = await rig.container.vectors.get_document_unscoped("tenant-a", doc_id)
    assert info.classification.value == "internal"


# --- ingest policy over HTTP -------------------------------------------------------------


async def test_non_owner_reingest_under_the_same_doc_id_is_403(rig: ApiRig) -> None:
    doc_id = await seed(rig)

    response = await rig.ingest(CONTENT, headers=DAVE, doc_id=doc_id)

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "DOCUMENT_OWNER_REQUIRED"


async def test_owner_and_admin_may_reingest(rig: ApiRig) -> None:
    doc_id = await seed(rig)

    assert (await rig.ingest(CONTENT, headers=ALICE)).status_code == 202
    assert (await rig.ingest(CONTENT, headers=ADMIN)).status_code == 202
    info = await rig.container.vectors.get_document_unscoped("tenant-a", doc_id)
    assert info.owner_user_id == "alice"


async def test_reingest_over_an_unreadable_document_is_409(rig: ApiRig) -> None:
    doc_id = await seed(rig, CAROL_RESTRICTED, "restricted")

    response = await rig.ingest(b"different bytes entirely", headers=ALICE, doc_id=doc_id)

    assert response.status_code == 409


async def test_ingest_cap_is_a_429_with_no_job_created(make_rig: RigFactory) -> None:
    embeddings = BlockingEmbeddings()
    rig = await make_rig(
        models=FakeModelProvider(embeddings=embeddings), ingest_max_active_jobs_per_tenant=1
    )
    first = await _post_ingest(rig.client, b"first document body", ALICE)
    assert first.status_code == 202

    second = await _post_ingest(rig.client, b"second document body", ALICE)

    assert second.status_code == 429
    assert second.json()["error"]["code"] == "INGEST_CAPACITY_EXCEEDED"
    assert await rig.container.jobs.count_active("tenant-a") == 1
    other = await _post_ingest(rig.client, b"another tenant body", OTHER_TENANT)
    assert other.status_code == 202
    embeddings.release.set()
    await rig.container.ingestion.wait_idle()
    await asyncio.sleep(0)


async def _post_ingest(client: AsyncClient, content: bytes, headers):
    return await client.post(
        "/api/v1/rag/ingest",
        headers=headers,
        files={"file": ("doc.txt", content, "text/plain")},
        data={"classification": "internal"},
    )
