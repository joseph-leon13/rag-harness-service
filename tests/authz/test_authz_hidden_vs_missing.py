"""Hidden looks exactly like missing, byte for byte, on every id-bearing operation.

Every operation OpenAPI declares with a path parameter ending in `_id` is driven here, on both
backends: documents (hidden by classification, department, region, a gate tag or another tenant),
jobs (another tenant), threads (another user's or another tenant's existing thread: threads are
namespaced per tenant and user, so a thread the caller does not own is simply missing for them) and
feedback candidates (whose source documents the reviewer can no longer read). The caller asks about
the hidden id and about an id that does not exist. Status, headers (except `date`) and body bytes
must be identical once the requested id is masked (the two ids have the same length, so the masked
bytes are the whole difference). An id-bearing operation that this module does not cover, or a
covered one that no longer exists, fails `test_every_id_bearing_operation_is_covered`.

The one place existence is observable on purpose is a re-ingest under an explicit doc_id: a caller
who must be refused a collision learns the id is taken. It is asserted below as a documented
residual, and the default id (a hash of tenant, user and bytes) does not have it.
"""

import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from rag_harness_service.container import create_app
from tests.api.apihelpers import (
    HIGH_CONFIDENCE_DOC,
    HIGH_CONFIDENCE_QUESTION,
    LOW_CONFIDENCE_DOC,
    LOW_CONFIDENCE_QUESTION,
    ApiRig,
)
from tests.api.conftest import RigFactory
from tests.api.conftest import make_rig as make_rig  # reuse the API rig factory as-is
from tests.fakes import FakeModelProvider, ScriptedChatModel, auth_header, make_settings

DOCS = "/api/v1/rag/documents"
JOBS = "/api/v1/rag/ingest"

# Every operation this module drives. The enumeration test compares it with OpenAPI.
COVERED_OPERATIONS = {
    ("GET", "/api/v1/rag/documents/{doc_id}"),
    ("PATCH", "/api/v1/rag/documents/{doc_id}"),
    ("DELETE", "/api/v1/rag/documents/{doc_id}"),
    ("GET", "/api/v1/rag/ingest/{job_id}"),
    ("POST", "/api/v1/rag/threads/{thread_id}/resume"),
    ("POST", "/api/v1/rag/threads/{thread_id}/rewind"),
    ("GET", "/api/v1/rag/threads/{thread_id}/checkpoints"),
    ("POST", "/api/v1/feedback/candidates/{feedback_id}/review"),
}
ID_PARAMETER = re.compile(r"\{[A-Za-z0-9_]*_id\}")  # any path parameter named `..._id`


def id_bearing_operations(openapi: dict[str, Any]) -> set[tuple[str, str]]:
    """Every (METHOD, path) whose path carries a document or job id."""
    return {
        (method.upper(), path)
        for path, item in openapi["paths"].items()
        if ID_PARAMETER.search(path)
        for method in item
    }


def uncovered(openapi: dict[str, Any], covered: set[tuple[str, str]]) -> set[tuple[str, str]]:
    return id_bearing_operations(openapi) ^ covered


# The viewer is an admin of tenant-a with the lowest clearance and no attributes: roles never
# widen what a caller can read, so every dimension below hides the document from them.
VIEWER = {"tenant_id": "tenant-a", "user_id": "alice", "clearance": "internal", "roles": ["admin"]}
OWNER = {
    "tenant_id": "tenant-a",
    "user_id": "carol",
    "clearance": "restricted",
    "department": "finance",
    "region": "eu",
    "tags": ["legal-hold"],
}
# dimension -> (owner token overrides, ingest arguments)
HIDING = {
    "classification": ({}, {"classification": "restricted"}),
    "department": ({}, {"department": "finance"}),
    "region": ({}, {"region": "eu"}),
    "tag": ({}, {"tags": ["legal-hold"]}),
    "tenant": ({"tenant_id": "tenant-b"}, {}),
}
DIMENSIONS = list(HIDING)


def postgres_settings(urls: Any) -> Any:
    return make_settings(storage_backend="postgres", checkpointer="postgres", database_url=urls.app)


@asynccontextmanager
async def postgres_rig(urls: Any) -> AsyncIterator[ApiRig]:
    chat = ScriptedChatModel()
    provider = FakeModelProvider(default_chat=chat)
    app = create_app(postgres_settings(urls), model_provider=provider)
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            yield ApiRig(app=app, client=client, models=provider, chat=chat)


@pytest.fixture(params=["memory", pytest.param("postgres", marks=pytest.mark.postgres)])
async def rig(request: pytest.FixtureRequest, make_rig: RigFactory) -> AsyncIterator[ApiRig]:
    if request.param == "memory":
        yield await make_rig()
        return
    async with postgres_rig(request.getfixturevalue("pg_clean")) as pg_rig:
        yield pg_rig


def comparable(response: Any, requested_id: str) -> tuple[int, list[tuple[str, str]], str]:
    """Status, headers except `date`, and the body with the requested id masked."""
    headers = sorted((k, v) for k, v in response.headers.items() if k != "date")
    body = response.text.replace(requested_id, "<ID>")
    return response.status_code, headers, body


async def seed_hidden_document(rig: ApiRig, dimension: str) -> str:
    owner_overrides, ingest_arguments = HIDING[dimension]
    owner = {**OWNER, **owner_overrides}
    response = await rig.ingest(
        HIGH_CONFIDENCE_DOC,
        headers=auth_header(**owner),
        doc_id=f"h-{dimension}",
        **{"classification": "internal", **ingest_arguments},
    )
    assert response.status_code == 202, response.text
    status = await rig.client.get(
        f"{JOBS}/{response.json()['job_id']}", headers=auth_header(**owner)
    )
    assert status.json()["status"] == "completed", status.text  # positive control: it is stored
    return f"h-{dimension}"


def missing_twin(hidden_id: str) -> str:
    return "m" + hidden_id[1:]  # same length, so only existence differs


@pytest.mark.parametrize("dimension", DIMENSIONS)
@pytest.mark.parametrize("method", ["GET", "PATCH", "DELETE"])
async def test_a_hidden_document_answers_byte_for_byte_like_a_missing_one(
    rig: ApiRig, dimension: str, method: str
) -> None:
    hidden_id = await seed_hidden_document(rig, dimension)
    missing_id = missing_twin(hidden_id)
    kwargs = {"json": {"classification": "public"}} if method == "PATCH" else {}

    async def ask(doc_id: str):
        return await rig.client.request(
            method, f"{DOCS}/{doc_id}", headers=auth_header(**VIEWER), **kwargs
        )

    hidden, missing = await ask(hidden_id), await ask(missing_id)

    assert missing.status_code == 404, missing.text  # the control: a missing id is a 404
    assert comparable(hidden, hidden_id) == comparable(missing, missing_id)
    assert hidden.json()["error"]["details"] == {"doc_id": hidden_id}  # same shape: one key


@pytest.mark.parametrize("dimension", DIMENSIONS)
async def test_an_attempted_write_to_a_hidden_document_changes_nothing(
    rig: ApiRig, dimension: str
) -> None:
    hidden_id = await seed_hidden_document(rig, dimension)
    viewer = auth_header(**VIEWER)

    await rig.client.patch(f"{DOCS}/{hidden_id}", headers=viewer, json={"classification": "public"})
    await rig.client.delete(f"{DOCS}/{hidden_id}", headers=viewer)

    owner_overrides, _ = HIDING[dimension]
    owner_view = await rig.client.get(
        f"{DOCS}/{hidden_id}", headers=auth_header(**{**OWNER, **owner_overrides})
    )
    assert owner_view.status_code == 200, owner_view.text
    assert owner_view.json()["classification"] != "public"


async def test_a_job_of_another_tenant_answers_byte_for_byte_like_a_missing_job(
    rig: ApiRig,
) -> None:
    other = auth_header(tenant_id="tenant-b", user_id="bob", clearance="internal")
    response = await rig.ingest(HIGH_CONFIDENCE_DOC, headers=other)
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    missing_id = "0" * len(job_id)
    own = await rig.client.get(f"{JOBS}/{job_id}", headers=other)
    assert own.status_code == 200  # positive control: the owner reads it

    hidden = await rig.client.get(f"{JOBS}/{job_id}", headers=auth_header(**VIEWER))
    missing = await rig.client.get(f"{JOBS}/{missing_id}", headers=auth_header(**VIEWER))

    assert missing.status_code == 404
    assert comparable(hidden, job_id) == comparable(missing, missing_id)


THREADS = "/api/v1/rag/threads"
THREAD_OWNER = {"tenant_id": "tenant-a", "user_id": "alice", "clearance": "internal"}
THREAD_VIEWERS = {
    "other-user": {"tenant_id": "tenant-a", "user_id": "bob", "clearance": "internal"},
    "other-tenant": {"tenant_id": "tenant-b", "user_id": "alice", "clearance": "internal"},
}
THREAD_CALLS = {
    "resume": ("POST", "{base}/resume", {"json": {"approved": True}}),
    "rewind": ("POST", "{base}/rewind", {"json": {"checkpoint_id": "anything"}}),
    "checkpoints": ("GET", "{base}/checkpoints", {}),
}


@pytest.mark.parametrize("viewer", list(THREAD_VIEWERS))
@pytest.mark.parametrize("operation", list(THREAD_CALLS))
async def test_another_callers_thread_answers_byte_for_byte_like_a_missing_thread(
    rig: ApiRig, viewer: str, operation: str
) -> None:
    owner = auth_header(**THREAD_OWNER)
    await rig.seed(LOW_CONFIDENCE_DOC, headers=owner)
    first = await rig.client.post(
        "/api/v1/rag/query",
        headers=owner,
        json={"question": LOW_CONFIDENCE_QUESTION, "thread_id": "pair"},
    )
    assert first.json()["status"] == "awaiting_approval"  # a real, resumable thread
    method, template, kwargs = THREAD_CALLS[operation]

    async def ask(thread_id: str):
        return await rig.client.request(
            method,
            template.format(base=f"{THREADS}/{thread_id}"),
            headers=auth_header(**THREAD_VIEWERS[viewer]),
            **kwargs,
        )

    hidden, missing = await ask("pair"), await ask("pxir")

    assert missing.status_code == 404, missing.text
    assert comparable(hidden, "pair") == comparable(missing, "pxir")
    mine = await rig.client.get(f"{THREADS}/pair/checkpoints", headers=owner)
    assert mine.status_code == 200  # the thread exists and was not disturbed


FEEDBACK = "/api/v1/feedback"
SOURCE_OWNER = {"tenant_id": "tenant-a", "user_id": "alice", "clearance": "confidential"}
REVIEWER = {
    "tenant_id": "tenant-a",
    "user_id": "reviewer",
    "clearance": "internal",
    "roles": ["admin"],
}


async def test_a_candidate_whose_source_the_reviewer_cannot_read_answers_like_a_missing_one(
    rig: ApiRig,
) -> None:
    owner = auth_header(**{**SOURCE_OWNER, "clearance": "internal"})
    doc_id = (await rig.ingest(HIGH_CONFIDENCE_DOC, headers=owner)).json()["doc_id"]
    answered = await rig.client.post(
        "/api/v1/rag/query",
        headers=owner,
        json={"question": HIGH_CONFIDENCE_QUESTION, "thread_id": "fb"},
    )
    assert answered.json()["status"] == "answered"
    feedback = await rig.client.post(
        FEEDBACK,
        headers=owner,
        json={
            "trace_id": answered.json()["trace_id"],
            "rating": "down",
            "corrected_answer": "a corrected answer",
        },
    )
    assert feedback.status_code == 201, feedback.text
    feedback_id = feedback.json()["feedback_id"]
    raised = await rig.client.patch(
        f"{DOCS}/{doc_id}",
        headers=auth_header(**SOURCE_OWNER),
        json={"classification": "confidential"},
    )
    assert raised.status_code == 200, raised.text  # the source is now above the reviewer
    missing_id = "0" * len(feedback_id)

    async def review(candidate: str, **who):
        return await rig.client.post(
            f"{FEEDBACK}/candidates/{candidate}/review",
            headers=auth_header(**who),
            json={"decision": "approve"},
        )

    hidden, missing = await review(feedback_id, **REVIEWER), await review(missing_id, **REVIEWER)
    control = await review(feedback_id, **{**REVIEWER, "clearance": "confidential"})

    assert control.status_code == 200, control.text  # positive control: it is a real candidate
    assert missing.status_code == 404, missing.text
    assert comparable(hidden, feedback_id) == comparable(missing, missing_id)


async def test_the_owner_still_reads_what_the_viewer_cannot(rig: ApiRig) -> None:
    """Positive control for the whole matrix: the documents are really there."""
    for dimension in DIMENSIONS:
        hidden_id = await seed_hidden_document(rig, dimension)
        owner_overrides, _ = HIDING[dimension]
        owner = auth_header(**{**OWNER, **owner_overrides})
        assert (await rig.client.get(f"{DOCS}/{hidden_id}", headers=owner)).status_code == 200
        viewer = auth_header(**VIEWER)
        assert (await rig.client.get(f"{DOCS}/{hidden_id}", headers=viewer)).status_code == 404


# --- enumeration: an id-bearing operation this module does not cover fails -------------------


async def test_every_id_bearing_operation_is_covered(make_rig: RigFactory) -> None:
    rig = await make_rig()

    assert uncovered(rig.app.openapi(), COVERED_OPERATIONS) == set()
    assert len(id_bearing_operations(rig.app.openapi())) >= 8  # the scan sees the real API


def test_the_coverage_check_flags_a_new_id_bearing_operation_and_a_stale_row() -> None:
    spec = {
        "paths": {
            "/a/{doc_id}": {"get": {}, "post": {}},
            "/b/{job_id}": {"get": {}},
            "/c": {"get": {}},
            "/d/{trace_id}": {"get": {}},  # any `_id` parameter counts, not just doc and job ids
            "/flags/{name}": {"put": {}},  # not an id
        }
    }
    covered = {("GET", "/a/{doc_id}"), ("GET", "/b/{job_id}"), ("GET", "/gone/{doc_id}")}

    assert uncovered(spec, covered) == {
        ("POST", "/a/{doc_id}"),
        ("GET", "/gone/{doc_id}"),
        ("GET", "/d/{trace_id}"),
    }


# --- the documented residual and the closed default id -----------------------------------------


async def test_an_explicit_doc_id_still_reveals_existence_to_a_caller_who_reuses_it(
    rig: ApiRig,
) -> None:
    """Accepted residual: a caller refused a collision necessarily learns the id is taken."""
    hidden_id = await seed_hidden_document(rig, "classification")
    viewer = auth_header(**VIEWER)

    taken = await rig.ingest(b"other bytes", headers=viewer, doc_id=hidden_id)
    free = await rig.ingest(b"other bytes", headers=viewer, doc_id=missing_twin(hidden_id))

    assert taken.status_code == 409
    assert free.status_code == 202


async def test_the_default_doc_id_does_not_confirm_a_file_the_caller_cannot_read(
    rig: ApiRig,
) -> None:
    owner = auth_header(**OWNER)
    stored = await rig.ingest(HIGH_CONFIDENCE_DOC, headers=owner, classification="restricted")
    assert stored.status_code == 202, stored.text

    same_bytes = await rig.ingest(HIGH_CONFIDENCE_DOC, headers=auth_header(**VIEWER))

    assert same_bytes.status_code == 202, same_bytes.text
    assert same_bytes.json()["doc_id"] != stored.json()["doc_id"]
