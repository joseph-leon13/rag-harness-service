"""The single chokepoint for document write policy. Every function is pure and synchronous so it can
run as a repository guard under the per-(tenant, doc_id) write lock.

Every decision is the policy engine's: what the caller may SEE is `scope_for`, what it may DO is an
action (`document.override_owner`, `document.widen`). Nothing here compares a role or a
classification by hand.

Rules:
- Write only what you can read: a caller may create or replace a document only with attributes
  (classification, department, region, tags) that its own scope allows, so it cannot hand itself a
  document it could not read afterwards.
- Replace (re-ingest): the existing document must be readable, else a 409 that reveals nothing;
  a non-owner without `document.override_owner` is refused; a change that widens who can read the
  document (a lower classification, a dropped or different department or region, a removed gate
  tag) needs `document.widen`.
- Delete / reclassify: unreadable is indistinguishable from absent (the one `unavailable` 404); a
  non-owner without `document.override_owner` is refused. Reclassify also applies the two rules
  above to the new classification.
"""

from dataclasses import replace

from rag_harness_service.authz.actions import Action
from rag_harness_service.authz.engine import PolicyEngine
from rag_harness_service.authz.predicate import DocAttributes
from rag_harness_service.core.exceptions import (
    ClearanceExceededError,
    ConflictError,
    DeclassificationForbiddenError,
    DocumentOwnershipError,
    unavailable,
)
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.models.domain import DocumentInfo


def attributes_of(info: DocumentInfo) -> DocAttributes:
    return DocAttributes(info.classification, info.department, info.region, info.tags)


def visible(engine: PolicyEngine, identity: Identity, info: DocumentInfo) -> bool:
    """True when the caller may read the document (tenant is already scoped by the repository)."""
    return engine.scope_for(identity).allows(attributes_of(info))


def require_writable(engine: PolicyEngine, identity: Identity, new: DocAttributes) -> None:
    """ClearanceExceededError unless the caller could read a document carrying `new`."""
    scope = engine.scope_for(identity)
    if not scope.allows(DocAttributes(new.classification)):
        raise ClearanceExceededError(
            "classification exceeds the caller's clearance",
            details={"classification": new.classification.value},
        )
    if not scope.allows(new):
        raise ClearanceExceededError("the document's attributes exceed the caller's visibility")


def _require_owner_or_override(
    engine: PolicyEngine, identity: Identity, info: DocumentInfo
) -> None:
    if info.owner_user_id != identity.user_id and not engine.allows(
        identity, Action.DOCUMENT_OVERRIDE_OWNER
    ):
        raise DocumentOwnershipError("only the document owner or an admin may change this document")


def _require_widen_permission(
    engine: PolicyEngine, identity: Identity, info: DocumentInfo, new: DocAttributes
) -> None:
    old = attributes_of(info)
    if not engine.widens(old, new) or engine.allows(identity, Action.DOCUMENT_WIDEN):
        return
    if engine.widens(old, replace(old, classification=new.classification)):
        raise DeclassificationForbiddenError(
            "lowering the classification of an existing document requires the admin role"
        )
    raise DeclassificationForbiddenError(
        "widening who can read an existing document requires the admin role"
    )


def check_replace(
    engine: PolicyEngine,
    identity: Identity,
    existing: DocumentInfo | None,
    new: DocAttributes,
) -> None:
    require_writable(engine, identity, new)
    if existing is None:
        return
    if not visible(engine, identity, existing):
        # Never reveal the existing classification (or even that it is restricted).
        raise ConflictError("doc_id is not available")
    _require_owner_or_override(engine, identity, existing)
    _require_widen_permission(engine, identity, existing, new)


def check_mutation(engine: PolicyEngine, identity: Identity, existing: DocumentInfo) -> None:
    if not visible(engine, identity, existing):
        raise unavailable("document", existing.doc_id)
    _require_owner_or_override(engine, identity, existing)


def check_reclassify(
    engine: PolicyEngine,
    identity: Identity,
    existing: DocumentInfo,
    new: Classification,
) -> None:
    check_mutation(engine, identity, existing)
    target = DocAttributes(new, existing.department, existing.region, existing.tags)
    require_writable(engine, identity, target)
    _require_widen_permission(engine, identity, existing, target)
