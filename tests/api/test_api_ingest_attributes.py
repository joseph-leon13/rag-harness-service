"""Ingest with document attributes: the form, the write-what-you-can-read rule, widening, and the
default document id (a hash of tenant, user and bytes)."""

import pytest

from rag_harness_service.core.security.identity import Identity
from rag_harness_service.services.ingestion import content_doc_id
from tests.api.apihelpers import HIGH_CONFIDENCE_DOC, ApiRig
from tests.fakes import auth_header

DOCS = "/api/v1/rag/documents"
JOBS = "/api/v1/rag/ingest"

HELD = {
    "user_id": "alice",
    "clearance": "confidential",
    "department": "finance",
    "region": "eu",
    "tags": ["legal-hold"],
}
ADMIN = {**HELD, "user_id": "boss", "roles": ["admin"]}


async def job_of(rig: ApiRig, response) -> dict:
    assert response.status_code == 202, response.text
    status = await rig.client.get(
        f"{JOBS}/{response.json()['job_id']}", headers=auth_header(**HELD)
    )
    return status.json()


async def test_attributes_flow_from_the_form_to_the_job_and_the_document(rig: ApiRig) -> None:
    response = await rig.ingest(
        HIGH_CONFIDENCE_DOC,
        headers=auth_header(**HELD),
        department="finance",
        region="eu",
        tags=["legal-hold", "audited"],
    )

    job = await job_of(rig, response)
    document = await rig.client.get(f"{DOCS}/{job['doc_id']}", headers=auth_header(**HELD))

    assert job["status"] == "completed", job
    expected = {"department": "finance", "region": "eu", "tags": ["audited", "legal-hold"]}
    assert {key: job[key] for key in expected} == expected
    assert {key: document.json()[key] for key in expected} == expected


async def test_a_document_without_attributes_reports_none_and_an_empty_list(rig: ApiRig) -> None:
    job = await job_of(rig, await rig.ingest(HIGH_CONFIDENCE_DOC, headers=auth_header(**HELD)))

    assert (job["department"], job["region"], job["tags"]) == (None, None, [])


async def test_an_empty_form_value_means_no_attribute(rig: ApiRig) -> None:
    job = await job_of(
        rig, await rig.ingest(HIGH_CONFIDENCE_DOC, headers=auth_header(**HELD), department="")
    )

    assert job["department"] is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"department": "Finance"},  # upper case
        {"region": "eu west"},  # a space
        {"department": "-x"},  # must start alphanumeric
        {"tags": ["ok", "bad tag"]},
        {"tags": [f"t{i}" for i in range(33)]},  # more than 32
        {"region": "x" * 65},
    ],
)
async def test_a_malformed_attribute_is_a_422_and_nothing_is_stored(
    rig: ApiRig, overrides: dict
) -> None:
    response = await rig.ingest(HIGH_CONFIDENCE_DOC, headers=auth_header(**HELD), **overrides)

    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "INVALID_REQUEST"
    assert await rig.container.jobs.count_active("tenant-a") == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"classification": "restricted"},  # above clearance
        {"department": "hr"},  # a department the caller is not in
        {"region": "us"},  # a region the caller is not in
        {"tags": ["hr-only"]},  # a gate tag the caller does not hold
    ],
    ids=["classification", "department", "region", "tag"],
)
async def test_a_caller_cannot_ingest_a_document_it_could_not_read_afterwards(
    rig: ApiRig, overrides: dict
) -> None:
    response = await rig.ingest(HIGH_CONFIDENCE_DOC, headers=auth_header(**HELD), **overrides)

    assert response.status_code == 403, response.text
    assert response.json()["error"]["code"] == "CLASSIFICATION_EXCEEDS_CLEARANCE"
    assert await rig.container.jobs.count_active("tenant-a") == 0


async def test_an_admin_is_bound_by_the_same_rule(rig: ApiRig) -> None:
    response = await rig.ingest(HIGH_CONFIDENCE_DOC, headers=auth_header(**ADMIN), department="hr")

    assert response.status_code == 403, response.text


@pytest.mark.parametrize(
    "widened",
    [
        {"classification": "internal"},
        {"department": None},
        {"region": None},
        {"tags": []},
    ],
    ids=["classification", "department", "region", "tag"],
)
async def test_widening_a_document_by_re_ingest_needs_the_admin_action(
    rig: ApiRig, widened: dict
) -> None:
    first = {"classification": "confidential", "department": "finance", "region": "eu"}
    first_response = await rig.ingest(
        HIGH_CONFIDENCE_DOC,
        headers=auth_header(**HELD),
        doc_id="doc-w",
        tags=["legal-hold"],
        **first,
    )
    assert first_response.status_code == 202, first_response.text
    second = {**first, "tags": ["legal-hold"], **widened}
    second = {k: v for k, v in second.items() if v is not None}

    refused = await rig.ingest(b"v2 bytes", headers=auth_header(**HELD), doc_id="doc-w", **second)
    allowed = await rig.ingest(b"v2 bytes", headers=auth_header(**ADMIN), doc_id="doc-w", **second)

    assert refused.status_code == 403, refused.text
    assert refused.json()["error"]["code"] == "DECLASSIFICATION_FORBIDDEN"
    assert allowed.status_code == 202, allowed.text


async def test_narrowing_by_re_ingest_needs_no_special_action(rig: ApiRig) -> None:
    await rig.ingest(HIGH_CONFIDENCE_DOC, headers=auth_header(**HELD), doc_id="doc-n")

    response = await rig.ingest(
        b"v2 bytes", headers=auth_header(**HELD), doc_id="doc-n", department="finance"
    )

    assert response.status_code == 202, response.text


# --- the default document id --------------------------------------------------------------------


async def test_the_default_id_is_stable_for_one_caller_and_differs_between_callers(
    rig: ApiRig,
) -> None:
    alice, dave = auth_header(user_id="alice"), auth_header(user_id="dave")
    other_tenant = auth_header(user_id="alice", tenant_id="tenant-b")

    first = (await rig.ingest(HIGH_CONFIDENCE_DOC, headers=alice)).json()["doc_id"]
    again = (await rig.ingest(HIGH_CONFIDENCE_DOC, headers=alice)).json()["doc_id"]
    by_dave = (await rig.ingest(HIGH_CONFIDENCE_DOC, headers=dave)).json()["doc_id"]
    in_other_tenant = (await rig.ingest(HIGH_CONFIDENCE_DOC, headers=other_tenant)).json()["doc_id"]

    assert first == again  # the same caller re-submitting the same bytes replaces its own document
    assert len({first, by_dave, in_other_tenant}) == 3
    assert all(len(doc_id) == 32 for doc_id in (first, by_dave, in_other_tenant))


def test_the_default_id_hashes_tenant_and_user_unambiguously() -> None:
    from rag_harness_service.core.security.identity import Classification

    def of(tenant: str, user: str, content: bytes = b"x") -> str:
        return content_doc_id(Identity(tenant, user, Classification.PUBLIC), content)

    assert of("a", "bc") != of("ab", "c")  # the separator keeps the fields apart
    assert of("t", "u", b"x") != of("t", "u", b"y")
    assert of("t", "u") == of("t", "u")
