"""RAG endpoints: query, stream, resume, rewind, checkpoints, ingest."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import StreamingResponse

from rag_harness_service.api.deps import (
    get_identity,
    get_ingestion,
    get_rag,
    get_settings_dep,
    require_action,
)
from rag_harness_service.api.sse import SSE_HEADERS, SSE_MEDIA_TYPE, encode_stream
from rag_harness_service.authz.actions import Action
from rag_harness_service.core.config import Settings
from rag_harness_service.core.exceptions import PayloadTooLargeError
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.core.text import StorableText
from rag_harness_service.schemas.rag import (
    CheckpointListResponse,
    IngestAccepted,
    IngestJobResponse,
    QueryRequest,
    QueryResponse,
    ResumeRequest,
    RewindRequest,
)
from rag_harness_service.services.contracts import RagServiceProtocol
from rag_harness_service.services.ingestion import IngestionService

# Router-level dependency: a new route cannot forget authentication.
router = APIRouter(prefix="/rag", tags=["rag"], dependencies=[Depends(get_identity)])

Rag = Annotated[RagServiceProtocol, Depends(get_rag)]
Ingestion = Annotated[IngestionService, Depends(get_ingestion)]
AppSettings = Annotated[Settings, Depends(get_settings_dep)]


def _may(action: Action):
    return Depends(require_action(action))


Querier = Annotated[Identity, _may(Action.RAG_QUERY)]
Resumer = Annotated[Identity, _may(Action.RAG_RESUME)]
Rewinder = Annotated[Identity, _may(Action.RAG_REWIND)]
CheckpointReader = Annotated[Identity, _may(Action.RAG_CHECKPOINTS)]
Ingester = Annotated[Identity, _may(Action.INGEST_SUBMIT)]
IngestStatusReader = Annotated[Identity, _may(Action.INGEST_STATUS)]


@router.post("/query")
async def query(body: QueryRequest, identity: Querier, rag: Rag) -> QueryResponse:
    return await rag.query(identity, body)


@router.post("/query/stream")
async def query_stream(body: QueryRequest, identity: Querier, rag: Rag) -> StreamingResponse:
    # Open (and so validate) BEFORE building the response: once a StreamingResponse starts, the
    # status line is already 200 and a validation failure could only be an in-band event.
    stream = await rag.open_stream(identity, body)
    return StreamingResponse(
        encode_stream(stream), media_type=SSE_MEDIA_TYPE, headers=dict(SSE_HEADERS)
    )


@router.post("/threads/{thread_id}/resume")
async def resume(
    thread_id: StorableText, body: ResumeRequest, identity: Resumer, rag: Rag
) -> QueryResponse:
    return await rag.resume(identity, thread_id, body)


@router.post("/threads/{thread_id}/rewind")
async def rewind(
    thread_id: StorableText, body: RewindRequest, identity: Rewinder, rag: Rag
) -> QueryResponse:
    return await rag.rewind(identity, thread_id, body)


@router.get("/threads/{thread_id}/checkpoints")
async def list_checkpoints(
    thread_id: StorableText, identity: CheckpointReader, rag: Rag
) -> CheckpointListResponse:
    return await rag.list_checkpoints(identity, thread_id)


@router.post("/ingest", status_code=202)
async def ingest(
    identity: Ingester,
    ingestion: Ingestion,
    settings: AppSettings,
    file: Annotated[UploadFile, File()],
    classification: Annotated[Classification, Form()],
    doc_id: Annotated[StorableText | None, Form()] = None,
    department: Annotated[StorableText | None, Form()] = None,
    region: Annotated[StorableText | None, Form()] = None,
    tags: Annotated[list[StorableText] | None, Form()] = None,
) -> IngestAccepted:
    # Read one byte past the cap: enough to know it is too large without buffering the rest.
    content = await file.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise PayloadTooLargeError(
            "upload exceeds the size limit", details={"max_bytes": settings.max_upload_bytes}
        )
    job = await ingestion.submit(
        identity,
        filename=file.filename or "upload",
        content=content,
        classification=classification,
        doc_id=doc_id or None,
        department=department,
        region=region,
        tags=tags or (),
    )
    return IngestAccepted(job_id=job.job_id, doc_id=job.doc_id, status=job.status)


@router.get("/ingest/{job_id}")
async def get_ingest_job(
    job_id: StorableText, identity: IngestStatusReader, ingestion: Ingestion
) -> IngestJobResponse:
    job = await ingestion.get_job(identity, job_id)
    return IngestJobResponse(
        job_id=job.job_id,
        doc_id=job.doc_id,
        source_name=job.source_name,
        classification=job.classification,
        department=job.department,
        region=job.region,
        tags=sorted(job.tags),
        status=job.status,
        error=job.error,
        chunk_count=job.chunk_count,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )
