"""Visibility scopes for tests: the only way a test mints one is through the policy engine.

`scope_for` is the test twin of `PolicyEngine.scope_for(identity)`; `scope_allowing` turns the
"which classifications may this caller read" sets that older tests were written with into the scope
of a caller whose clearance gives exactly that set.
"""

from functools import cache

from rag_harness_service.authz.engine import PolicyEngine
from rag_harness_service.authz.loader import load_policy
from rag_harness_service.authz.predicate import DocAttributes
from rag_harness_service.authz.scope import VisibilityScope
from rag_harness_service.core.security.identity import Classification, Identity


@cache
def default_engine() -> PolicyEngine:
    return PolicyEngine(load_policy("builtin:default"))


def scope_for(
    tenant_id: str, clearance: Classification = Classification.RESTRICTED, **attributes
) -> VisibilityScope:
    """The default policy's scope for a caller of `tenant_id` with this clearance and attributes
    (`departments=`, `regions=`, `tags=`)."""
    identity = Identity(
        tenant_id=tenant_id, user_id="scope-user", clearance=clearance, **attributes
    )
    return default_engine().scope_for(identity)


def scope_allowing(tenant_id: str, allowed: frozenset[Classification]) -> VisibilityScope:
    """The scope of a caller who may read exactly `allowed` (a set closed downwards: a clearance
    reads everything at or below it). An empty or gapped set is not a clearance and is refused."""
    if not allowed:
        raise ValueError("no clearance reads nothing; build the scenario differently")
    clearance = max(allowed, key=lambda c: c.rank)
    if allowed != frozenset(c for c in Classification if c.rank <= clearance.rank):
        raise ValueError(f"{sorted(c.value for c in allowed)} is not what any clearance can read")
    return scope_for(tenant_id, clearance)


def readable_classifications(identity: Identity) -> frozenset[Classification]:
    """The classifications the default policy lets this caller read (attribute-free documents)."""
    scope = default_engine().scope_for(identity)
    return frozenset(c for c in Classification if scope.allows(DocAttributes(c)))
