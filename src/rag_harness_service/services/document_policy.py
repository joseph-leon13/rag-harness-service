"""The single chokepoint for document mutation policy. Every function is pure and synchronous so
it can run as a repository guard under the per-(tenant, doc_id) write lock.

Rules (reads stay governed by classification alone; mutations additionally need ownership):
- Replace (re-ingest): the existing document must be readable, else a 409 that reveals nothing;
  a non-owner who is not admin is refused; lowering the classification needs admin.
- Delete / reclassify: unreadable is indistinguishable from absent (404); a non-owner who is not
  admin is refused. Reclassify also needs the new level within the caller's clearance, and
  lowering needs admin.
"""

from rag_harness_service.core.exceptions import (
    ClearanceExceededError,
    ConflictError,
    DeclassificationForbiddenError,
    DocumentNotFoundError,
    DocumentOwnershipError,
)
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.models.domain import DocumentInfo


def visible(identity: Identity, info: DocumentInfo) -> bool:
    """True when the caller may read the document (tenant is already scoped by the repository)."""
    return identity.can_access(info.classification)


def _require_owner_or_admin(identity: Identity, info: DocumentInfo, admin_role: str) -> None:
    if info.owner_user_id != identity.user_id and not identity.has_role(admin_role):
        raise DocumentOwnershipError("only the document owner or an admin may change this document")


def _require_admin_to_lower(
    identity: Identity, info: DocumentInfo, new: Classification, admin_role: str
) -> None:
    if new.rank < info.classification.rank and not identity.has_role(admin_role):
        raise DeclassificationForbiddenError(
            "lowering the classification of an existing document requires the admin role"
        )


def check_replace(
    identity: Identity,
    existing: DocumentInfo | None,
    new: Classification,
    *,
    admin_role: str,
) -> None:
    if existing is None:
        return
    if not visible(identity, existing):
        # Never reveal the existing classification (or even that it is restricted).
        raise ConflictError("doc_id is not available")
    _require_owner_or_admin(identity, existing, admin_role)
    _require_admin_to_lower(identity, existing, new, admin_role)


def check_mutation(identity: Identity, existing: DocumentInfo, *, admin_role: str) -> None:
    if not visible(identity, existing):
        raise DocumentNotFoundError("document not found")
    _require_owner_or_admin(identity, existing, admin_role)


def check_reclassify(
    identity: Identity,
    existing: DocumentInfo,
    new: Classification,
    *,
    admin_role: str,
) -> None:
    check_mutation(identity, existing, admin_role=admin_role)
    if not identity.can_access(new):
        raise ClearanceExceededError(
            "classification exceeds the caller's clearance",
            details={"classification": new.value},
        )
    _require_admin_to_lower(identity, existing, new, admin_role)
