"""Job status across the hiding dimensions.

The byte-for-byte hidden-vs-missing matrix in tests/authz covers documents on every dimension, but
jobs only across tenants. Within a tenant, job status is not object-authorized: any user holding a
job id may read it (a documented residual; job ids are random). This pins that behaviour per
dimension, so a change in either direction is noticed."""

import pytest

from tests.api.apihelpers import HIGH_CONFIDENCE_DOC, ApiRig
from tests.authz.test_authz_hidden_vs_missing import (
    DOCS,
    HIDING,
    JOBS,
    OWNER,
    VIEWER,
    make_rig,  # noqa: F401
    rig,  # noqa: F401
)
from tests.fakes import auth_header

SAME_TENANT = [name for name, (owner, _) in HIDING.items() if "tenant_id" not in owner]


@pytest.mark.parametrize("dimension", SAME_TENANT)
async def test_a_job_id_still_reads_the_status_of_a_document_the_caller_cannot_read(
    rig: ApiRig,  # noqa: F811
    dimension: str,
) -> None:
    _, ingest_arguments = HIDING[dimension]
    accepted = await rig.ingest(
        HIGH_CONFIDENCE_DOC,
        headers=auth_header(**OWNER),
        **{"classification": "internal", **ingest_arguments},
    )
    assert accepted.status_code == 202, accepted.text
    job_id, doc_id = accepted.json()["job_id"], accepted.json()["doc_id"]
    viewer = auth_header(**VIEWER)

    document = await rig.client.get(f"{DOCS}/{doc_id}", headers=viewer)
    job = await rig.client.get(f"{JOBS}/{job_id}", headers=viewer)

    assert document.status_code == 404  # control: the document itself is hidden from the viewer
    assert job.status_code == 200 and job.json()["doc_id"] == doc_id
