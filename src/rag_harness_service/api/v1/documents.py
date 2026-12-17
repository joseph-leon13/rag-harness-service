"""Document management endpoints. Auth is enforced at router level; ownership and clearance
policy live in DocumentService (an unreadable document is a 404, same as a missing one)."""

from typing import Annotated

from fastapi import APIRouter, Depends

from rag_harness_service.api.deps import get_document_service, get_identity, require_action
from rag_harness_service.authz.actions import Action
from rag_harness_service.core.security.identity import Identity
from rag_harness_service.core.text import StorableText
from rag_harness_service.models.domain import DocumentInfo
from rag_harness_service.schemas.documents import DocumentResponse, ReclassifyRequest
from rag_harness_service.services.documents import DocumentService

router = APIRouter(
    prefix="/rag/documents", tags=["documents"], dependencies=[Depends(get_identity)]
)

DocumentServiceDep = Annotated[DocumentService, Depends(get_document_service)]
Reader = Annotated[Identity, Depends(require_action(Action.DOCUMENT_READ))]
Updater = Annotated[Identity, Depends(require_action(Action.DOCUMENT_UPDATE))]
Deleter = Annotated[Identity, Depends(require_action(Action.DOCUMENT_DELETE))]


def to_response(identity: Identity, info: DocumentInfo) -> DocumentResponse:
    return DocumentResponse(
        doc_id=info.doc_id,
        source_name=info.source_name,
        classification=info.classification,
        department=info.department,
        region=info.region,
        tags=sorted(info.tags),
        chunk_count=info.chunk_count,
        embedding_model=info.embedding_model,
        created_at=info.created_at,
        updated_at=info.updated_at,
        owned_by_caller=info.owner_user_id == identity.user_id,
    )


@router.get("/{doc_id}")
async def get_document(
    doc_id: StorableText, identity: Reader, service: DocumentServiceDep
) -> DocumentResponse:
    return to_response(identity, await service.get(identity, doc_id))


@router.patch("/{doc_id}")
async def reclassify_document(
    doc_id: StorableText,
    body: ReclassifyRequest,
    identity: Updater,
    service: DocumentServiceDep,
) -> DocumentResponse:
    return to_response(identity, await service.reclassify(identity, doc_id, body.classification))


@router.delete("/{doc_id}", status_code=204)
async def delete_document(
    doc_id: StorableText, identity: Deleter, service: DocumentServiceDep
) -> None:
    await service.delete(identity, doc_id)
