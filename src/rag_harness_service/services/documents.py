"""Document get/delete/reclassify with ownership and clearance policy.

Every mutation passes a guard built from services.document_policy, so the policy check runs
atomically under the repository's per-(tenant, doc_id) write lock against the row it changes.
A document the caller cannot read is reported exactly like a missing one.
"""

from rag_harness_service.core.config import Settings
from rag_harness_service.core.exceptions import DocumentNotFoundError, InvalidRequestError
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.models.domain import DOC_ID_RE, DocumentInfo
from rag_harness_service.repositories.base import VectorRepository
from rag_harness_service.services import document_policy


def _validated(doc_id: str) -> str:
    if not DOC_ID_RE.fullmatch(doc_id):
        raise InvalidRequestError("doc_id must match [A-Za-z0-9._-]{1,128}")
    return doc_id


def _not_found(doc_id: str) -> DocumentNotFoundError:
    return DocumentNotFoundError("document not found", details={"doc_id": doc_id})


class DocumentService:
    def __init__(self, *, settings: Settings, vectors: VectorRepository) -> None:
        self._settings = settings
        self._vectors = vectors

    async def get(self, identity: Identity, doc_id: str) -> DocumentInfo:
        """DocumentNotFoundError when absent or not readable (no existence oracle)."""
        info = await self._vectors.get_document(identity.tenant_id, _validated(doc_id))
        if info is None or not document_policy.visible(identity, info):
            raise _not_found(doc_id)
        return info

    async def delete(self, identity: Identity, doc_id: str) -> int:
        """Returns the number of chunks removed."""
        removed = await self._vectors.delete_document(
            identity.tenant_id,
            _validated(doc_id),
            guard=lambda existing: document_policy.check_mutation(
                identity, existing, admin_role=self._settings.admin_role
            ),
        )
        if removed == 0:
            raise _not_found(doc_id)
        return removed

    async def reclassify(
        self, identity: Identity, doc_id: str, classification: Classification
    ) -> DocumentInfo:
        updated = await self._vectors.reclassify_document(
            identity.tenant_id,
            _validated(doc_id),
            classification,
            guard=lambda existing: document_policy.check_reclassify(
                identity, existing, classification, admin_role=self._settings.admin_role
            ),
        )
        if updated is None:
            raise _not_found(doc_id)
        return updated
