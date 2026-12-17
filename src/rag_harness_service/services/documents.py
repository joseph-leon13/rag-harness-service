"""Document get/delete/reclassify with ownership and visibility policy.

Reads go through the scoped repository read, so a document the caller cannot read never reaches
this module. Every mutation passes a guard built from services.document_policy, so the policy
check runs atomically under the repository's per-(tenant, doc_id) write lock against the row it
changes. A document the caller cannot read is reported exactly like a missing one: both answers are
built by `unavailable("document", doc_id)`, the only constructor of that error.
"""

from rag_harness_service.authz.engine import PolicyEngine
from rag_harness_service.core.exceptions import InvalidRequestError, unavailable
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.models.domain import DOC_ID_RE, DocumentInfo
from rag_harness_service.repositories.base import VectorRepository
from rag_harness_service.services import document_policy


def _validated(doc_id: str) -> str:
    if not DOC_ID_RE.fullmatch(doc_id):
        raise InvalidRequestError("doc_id must match [A-Za-z0-9._-]{1,128}")
    return doc_id


class DocumentService:
    def __init__(self, *, vectors: VectorRepository, policy: PolicyEngine) -> None:
        self._vectors = vectors
        self._policy = policy

    async def get(self, identity: Identity, doc_id: str) -> DocumentInfo:
        """DocumentNotFoundError when absent or not readable (no existence oracle)."""
        info = await self._vectors.get_visible_document(
            identity.tenant_id, _validated(doc_id), scope=self._policy.scope_for(identity)
        )
        if info is None:
            raise unavailable("document", doc_id)
        return info

    async def delete(self, identity: Identity, doc_id: str) -> int:
        """Returns the number of chunks removed."""
        removed = await self._vectors.delete_document(
            identity.tenant_id,
            _validated(doc_id),
            guard=lambda existing: document_policy.check_mutation(self._policy, identity, existing),
        )
        if removed == 0:
            raise unavailable("document", doc_id)
        return removed

    async def reclassify(
        self, identity: Identity, doc_id: str, classification: Classification
    ) -> DocumentInfo:
        updated = await self._vectors.reclassify_document(
            identity.tenant_id,
            _validated(doc_id),
            classification,
            guard=lambda existing: document_policy.check_reclassify(
                self._policy, identity, existing, classification
            ),
        )
        if updated is None:
            raise unavailable("document", doc_id)
        return updated
