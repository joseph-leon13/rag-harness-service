"""Temporary bridge: a VisibilityScope as today's allowed-classifications filter.

The Postgres statements still filter on `classification = ANY(...)` and the documents table has no
attribute columns yet, so every stored document is attribute-less and the scope reduces to a set of
classifications. The migration that adds the attribute columns replaces this module and the call
sites in `vector.py` with the scope's own SQL fragment.
"""

from rag_harness_service.authz.predicate import DocAttributes
from rag_harness_service.authz.scope import VisibilityScope
from rag_harness_service.core.security.identity import Classification


def refuse_attributes(
    what: str, department: str | None, region: str | None, tags: frozenset[str]
) -> None:
    """Fail closed: this backend has nowhere to store document attributes yet, and dropping them
    silently would leave the document visible to everyone."""
    if department is not None or region is not None or tags:
        raise ValueError(f"{what} carries document attributes, which this backend cannot store yet")


def classifications_readable_by(scope: VisibilityScope) -> frozenset[Classification]:
    return frozenset(c for c in Classification if scope.allows(DocAttributes(c)))
