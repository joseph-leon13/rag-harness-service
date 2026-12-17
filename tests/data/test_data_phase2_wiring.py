"""Phase 2 wiring: ingestion call sites, container fields, router and error contracts."""

from datetime import UTC, datetime

import pytest
from fastapi.routing import APIRoute

from rag_harness_service.api.v1.documents import router as documents_router
from rag_harness_service.container import build_container, create_app
from rag_harness_service.core.exceptions import (
    AuthorizationError,
    CandidateNotPendingError,
    ConflictError,
    DocumentNotFoundError,
    DocumentOwnershipError,
    FeedbackNotFoundError,
    IngestCapacityError,
    NotFoundError,
    ServiceUnavailableError,
)
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.models.domain import (
    EvalExample,
    ExecutionMode,
    FeedbackCandidateState,
    FeedbackRecord,
)
from rag_harness_service.repositories.memory import (
    InMemoryEvalDatasetRepository,
    InMemoryFeedbackRepository,
    InMemoryJobRepository,
    InMemoryVectorRepository,
)
from rag_harness_service.services.documents import DocumentService
from rag_harness_service.services.feedback import CandidateReviewService
from rag_harness_service.services.job_maintenance import JobMaintenance
from tests.data.test_data_ingestion_service import build, submit
from tests.fakes import FakeModelProvider, make_settings

BOB = Identity("tenant-a", "bob", Classification.INTERNAL)


# --- ingestion call sites ---------------------------------------------------------------------


async def test_ingestion_records_owner_source_and_embedding_model_on_the_document_row():
    service, _, vectors = build()
    job = await submit(service, filename="notes.txt")
    await service.wait_idle()

    info = await vectors.get_document_unscoped("tenant-a", job.doc_id)

    assert info.owner_user_id == "alice"
    assert info.source_name == "notes.txt"
    assert (info.embedding_model, info.embedding_dim) == ("embed", 256)
    assert info.classification is Classification.INTERNAL
    assert info.chunk_count == await vectors.count("tenant-a")


async def test_a_replacement_by_a_non_owner_reader_is_refused_and_the_owner_is_kept():
    # Owner-question default 1: only the owner or an admin may replace (the admin case is covered
    # by test_admin_may_replace_another_users_document_and_ownership_is_kept).
    service, _, vectors = build()
    job = await submit(service)
    await service.wait_idle()

    with pytest.raises(DocumentOwnershipError):
        await submit(service, BOB, filename="again.txt", doc_id=job.doc_id)

    info = await vectors.get_document_unscoped("tenant-a", job.doc_id)
    assert (info.owner_user_id, info.source_name) == ("alice", "notes.txt")


async def test_active_job_keys_lists_running_jobs_and_empties_when_done():
    service, _, _ = build()
    assert service.active_job_keys() == []

    job = await submit(service)

    assert service.active_job_keys() == [("tenant-a", job.job_id)]
    await service.wait_idle()
    assert service.active_job_keys() == []


# --- container --------------------------------------------------------------------------------


def test_container_wires_the_new_services_over_the_in_memory_repositories():
    container = build_container(make_settings(), model_provider=FakeModelProvider())

    assert isinstance(container.documents, DocumentService)
    assert isinstance(container.review, CandidateReviewService)
    assert isinstance(container.job_maintenance, JobMaintenance)
    assert isinstance(container.vectors, InMemoryVectorRepository)
    assert isinstance(container.jobs, InMemoryJobRepository)
    assert isinstance(container.feedback, InMemoryFeedbackRepository)
    assert isinstance(container.eval_dataset, InMemoryEvalDatasetRepository)


async def test_review_resolves_into_the_container_eval_dataset():
    container = build_container(make_settings(), model_provider=FakeModelProvider())
    await container.feedback.add(
        FeedbackRecord(
            "f1",
            "t1",
            "u",
            "tr",
            "down",
            None,
            "fix",
            FeedbackCandidateState.PENDING_REVIEW,
            datetime.now(UTC),
        )
    )

    await container.feedback.resolve_candidate(
        "t1",
        "f1",
        decision=FeedbackCandidateState.APPROVED,
        reviewer_id="admin",
        example=EvalExample("e1", "t1", "q", (), "fix", "f1"),
    )

    assert [e.example_id for e in await container.eval_dataset.list_for_tenant("t1")] == ["e1"]


async def test_lifespan_starts_and_stops_job_maintenance_cleanly():
    app = create_app(make_settings(), model_provider=FakeModelProvider())

    async with app.router.lifespan_context(app):
        assert app.state.container.job_maintenance is not None


def test_documents_router_serves_the_document_routes_behind_the_bearer_dependency():
    routes = {
        (method, route.path)
        for route in documents_router.routes
        if isinstance(route, APIRoute)
        for method in route.methods
    }

    assert documents_router.prefix == "/rag/documents"
    assert routes == {
        ("GET", "/rag/documents/{doc_id}"),
        ("PATCH", "/rag/documents/{doc_id}"),
        ("DELETE", "/rag/documents/{doc_id}"),
    }
    assert documents_router.dependencies  # the bearer dependency


# --- error contracts --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "parent", "code", "status"),
    [
        (DocumentNotFoundError, NotFoundError, "DOCUMENT_NOT_FOUND", 404),
        (FeedbackNotFoundError, NotFoundError, "FEEDBACK_NOT_FOUND", 404),
        (DocumentOwnershipError, AuthorizationError, "DOCUMENT_OWNER_REQUIRED", 403),
        (CandidateNotPendingError, ConflictError, "CANDIDATE_NOT_PENDING", 409),
        (IngestCapacityError, Exception, "INGEST_CAPACITY_EXCEEDED", 429),
        (ServiceUnavailableError, Exception, "SERVICE_UNAVAILABLE", 503),
    ],
)
def test_new_errors_have_stable_codes_statuses_and_hierarchy(error, parent, code, status):
    assert issubclass(error, parent)
    assert (error.code, error.http_status) == (code, status)


def test_stale_embeddings_execution_mode_value():
    assert ExecutionMode.RETRIEVAL_STALE_EMBEDDINGS.value == "retrieval_stale_embeddings"
