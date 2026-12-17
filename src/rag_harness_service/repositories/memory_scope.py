"""The one way the in-memory backend iterates documents for a READ.

`visible_entries(store, tenant_id, scope)` returns the tenant's documents the scope allows;
every read (search, lexical statistics, parents, counts) works over that result only, so a
document the caller may not read can neither be returned nor change a score or a count. The
memory twin of the SQL `visible` set. A source-scan gate allows `self._store` in the vector
repository only in an explicit method set (writes and by-design unscoped reads).
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING

from rag_harness_service.authz.predicate import DocAttributes
from rag_harness_service.authz.scope import VisibilityScope
from rag_harness_service.models.domain import DocumentInfo

if TYPE_CHECKING:
    from rag_harness_service.repositories.memory import _DocEntry


def attributes_of(info: DocumentInfo) -> DocAttributes:
    """What the policy sees of a stored document: the DocumentInfo is its only source."""
    return DocAttributes(
        classification=info.classification,
        department=info.department,
        region=info.region,
        tags=info.tags,
    )


def visible_entries(
    store: Mapping[str, Mapping[str, "_DocEntry"]], tenant_id: str, scope: VisibilityScope
) -> dict[str, "_DocEntry"]:
    """doc_id -> entry for the documents of `tenant_id` that `scope` allows."""
    if scope.tenant_id != tenant_id:
        raise ValueError("the visibility scope belongs to another tenant")
    return {
        doc_id: entry
        for doc_id, entry in store.get(tenant_id, {}).items()
        if scope.allows(attributes_of(entry.info))
    }
