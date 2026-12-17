"""The per-request visibility filter: the one object every read path takes.

`PolicyEngine.scope_for(identity)` is the only producer. A scope answers "may this caller read a
document with these attributes?" in two forms that come from the same compiled tree: `allows` for
code that holds a document, and `sql` for a query that must filter before it ranks or counts.
It carries the caller's tenant so a repository can refuse a scope minted for another tenant.
"""

from dataclasses import dataclass

from rag_harness_service.authz.predicate import All, DocAttributes, SqlFragment


@dataclass(frozen=True, slots=True)
class VisibilityScope:
    tenant_id: str
    predicate: All

    def allows(self, doc: DocAttributes) -> bool:
        """Attribute visibility only; the tenant check is the repository's (and RLS's)."""
        return self.predicate.matches(doc)

    def sql(self, alias: str) -> SqlFragment:
        """A parameterised boolean expression over `alias`'s classification, department, region
        and tags columns. The text depends on the policy only; the caller's values are parameters.
        """
        return self.predicate.sql(alias)
