"""Spec item 10 over HTTP: upload validation, async job lifecycle, tenant-scoped job reads."""

from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.services.ingestion import content_doc_id
from tests.api.apihelpers import ApiRig
from tests.api.conftest import RigFactory
from tests.fakes import auth_header

INGEST = "/api/v1/rag/ingest"


async def test_ingest_returns_202_then_job_completes(rig: ApiRig) -> None:
    content = b"the quick brown fox jumps over the lazy dog"
    response = await rig.ingest(content, filename="fox.txt")
    assert response.status_code == 202
    accepted = response.json()
    assert accepted["status"] in {"queued", "running", "completed"}
    # default doc_id hashes tenant, user and bytes, never the filename stem
    caller = Identity("tenant-a", "user-1", Classification.INTERNAL)
    assert accepted["doc_id"] == content_doc_id(caller, content)
    assert accepted["doc_id"] != "fox"

    job = await rig.client.get(f"{INGEST}/{accepted['job_id']}", headers=auth_header())
    assert job.status_code == 200
    body = job.json()
    assert body["status"] == "completed"
    assert body["error"] is None
    assert body["chunk_count"] >= 1
    assert body["source_name"] == "fox.txt"
    assert body["classification"] == "internal"
    assert await rig.container.vectors.count("tenant-a") == body["chunk_count"]


async def test_explicit_doc_id_is_used(rig: ApiRig) -> None:
    response = await rig.ingest(b"hello world text", doc_id="policy-2026")
    assert response.json()["doc_id"] == "policy-2026"


async def test_invalid_doc_id_is_422(rig: ApiRig) -> None:
    response = await rig.ingest(b"hello world text", doc_id="bad id/with slash")
    assert response.status_code == 422
    assert await rig.container.vectors.count("tenant-a") == 0


async def test_bad_classification_is_422_validation_error(rig: ApiRig) -> None:
    response = await rig.ingest(b"hello", classification="top-secret")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


async def test_missing_file_is_422(rig: ApiRig) -> None:
    response = await rig.client.post(
        INGEST, headers=auth_header(), data={"classification": "internal"}
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


async def test_missing_classification_is_422(rig: ApiRig) -> None:
    response = await rig.client.post(
        INGEST, headers=auth_header(), files={"file": ("a.txt", b"hello", "text/plain")}
    )
    assert response.status_code == 422


async def test_classification_above_clearance_is_403(rig: ApiRig) -> None:
    response = await rig.ingest(
        b"classified", headers=auth_header(clearance="internal"), classification="confidential"
    )
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "CLASSIFICATION_EXCEEDS_CLEARANCE"
    assert await rig.container.vectors.count("tenant-a") == 0


async def test_classification_at_clearance_is_allowed(rig: ApiRig) -> None:
    response = await rig.ingest(
        b"fine", headers=auth_header(clearance="confidential"), classification="confidential"
    )
    assert response.status_code == 202


async def test_unsupported_suffix_is_422(rig: ApiRig) -> None:
    response = await rig.ingest(b"MZ\x90\x00", filename="payload.exe")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE"


async def test_oversize_upload_is_413(make_rig: RigFactory) -> None:
    rig = await make_rig(max_upload_bytes=100)
    too_big = await rig.ingest(b"x" * 101)
    assert too_big.status_code == 413
    assert too_big.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"
    assert too_big.json()["error"]["details"] == {"max_bytes": 100}
    assert await rig.container.vectors.count("tenant-a") == 0

    exactly = await rig.ingest(b"y" * 100)
    assert exactly.status_code == 202


async def test_cross_tenant_job_is_404(rig: ApiRig) -> None:
    upload = await rig.ingest(b"tenant a document", headers=auth_header(tenant_id="tenant-a"))
    job_url = f"{INGEST}/{upload.json()['job_id']}"
    foreign = await rig.client.get(job_url, headers=auth_header(tenant_id="tenant-b"))
    assert foreign.status_code == 404
    assert foreign.json()["error"]["code"] == "JOB_NOT_FOUND"
    owner = await rig.client.get(job_url, headers=auth_header(tenant_id="tenant-a"))
    assert owner.status_code == 200


async def test_unknown_job_is_404(rig: ApiRig) -> None:
    response = await rig.client.get(f"{INGEST}/no-such-job", headers=auth_header())
    assert response.status_code == 404


async def test_extraction_failure_is_recorded_on_the_job_not_the_response(rig: ApiRig) -> None:
    response = await rig.ingest(b"   \n  ", filename="blank.txt")
    assert response.status_code == 202  # the failure never surfaces after the 202
    job = (
        await rig.client.get(f"{INGEST}/{response.json()['job_id']}", headers=auth_header())
    ).json()
    assert job["status"] == "failed"
    assert job["error"]
    assert job["chunk_count"] is None
    assert await rig.container.vectors.count("tenant-a") == 0


async def test_ingest_requires_authentication(rig: ApiRig) -> None:
    response = await rig.client.post(
        INGEST,
        files={"file": ("a.txt", b"hello", "text/plain")},
        data={"classification": "internal"},
    )
    assert response.status_code == 401
    assert (await rig.client.get(f"{INGEST}/x")).status_code == 401


async def test_reingesting_same_doc_id_replaces_chunks(rig: ApiRig) -> None:
    await rig.ingest(b"first version of the document", doc_id="doc-1")
    first = await rig.container.vectors.count("tenant-a")
    await rig.ingest(b"second version of the document", doc_id="doc-1")
    assert await rig.container.vectors.count("tenant-a") == first


RESTRICTED_HEADERS = auth_header(clearance="restricted", user_id="carol")


async def test_overwriting_unreadable_doc_is_409_envelope_without_classification_leak(
    rig: ApiRig,
) -> None:
    await rig.ingest(
        b"secret body", headers=RESTRICTED_HEADERS, classification="restricted", doc_id="d1"
    )
    before = await rig.container.vectors.count("tenant-a")

    response = await rig.ingest(b"overwrite", doc_id="d1")

    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "CONFLICT"
    assert error["message"] == "doc_id is not available"
    assert "restricted" not in response.text.lower()
    assert await rig.container.vectors.count("tenant-a") == before


async def test_declassifying_by_same_bytes_is_403_for_reader_and_409_for_non_reader(
    rig: ApiRig,
) -> None:
    content = b"identical bytes, default doc id is the caller's own hash"
    first = await rig.ingest(content, headers=RESTRICTED_HEADERS, classification="restricted")
    assert first.status_code == 202
    doc_id = first.json()["doc_id"]

    reader = await rig.ingest(content, headers=RESTRICTED_HEADERS, classification="public")
    assert reader.status_code == 403
    assert reader.json()["error"]["code"] == "DECLASSIFICATION_FORBIDDEN"

    outsider = await rig.ingest(content, classification="public", doc_id=doc_id)
    assert outsider.status_code == 409
    assert outsider.json()["error"]["message"] == "doc_id is not available"


async def test_admin_may_declassify_over_http(rig: ApiRig) -> None:
    content = b"admin lowers this one"
    await rig.ingest(content, headers=RESTRICTED_HEADERS, classification="restricted")
    admin = auth_header(clearance="restricted", roles=["admin"])

    response = await rig.ingest(content, headers=admin, classification="public")

    assert response.status_code == 202
