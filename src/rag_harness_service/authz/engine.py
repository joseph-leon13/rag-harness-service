"""The policy engine: the only place a caller's roles and visibility are decided.

Two separate questions, never mixed:
- what may this caller DO? `allows` / `require`, from the caller's ROLES and the role table;
- what may this caller SEE? `scope_for`, from the caller's clearance and attributes ONLY.

Roles never widen visibility: an admin reads exactly what its own clearance and attributes allow.
"""

from rag_harness_service.authz.actions import Action
from rag_harness_service.authz.loader import LoadedPolicy
from rag_harness_service.authz.predicate import DocAttributes, compile_rules
from rag_harness_service.authz.schema import (
    AttributeScope,
    ClassificationCeiling,
    TagGate,
    effective_actions,
)
from rag_harness_service.authz.scope import VisibilityScope
from rag_harness_service.core.exceptions import AuthorizationError
from rag_harness_service.core.security.identity import Identity


class PolicyEngine:
    def __init__(self, loaded: LoadedPolicy) -> None:
        self._loaded = loaded
        self._policy = loaded.policy
        self._actions_by_role = effective_actions(self._policy.roles)
        self._role_by_claim = {claim: role for role, claim in loaded.claim_by_role.items()}

    @property
    def checksum(self) -> str:
        return self._loaded.checksum

    def scope_for(self, identity: Identity) -> VisibilityScope:
        """The caller's visibility filter. A pure function of tenant, clearance and attributes."""
        return VisibilityScope(
            tenant_id=identity.tenant_id,
            predicate=compile_rules(self._policy.rules, identity),
        )

    def roles_of(self, identity: Identity) -> frozenset[str]:
        """The policy roles the token's claims grant; `default_roles` when none is recognised."""
        granted = {self._role_by_claim[c] for c in identity.roles if c in self._role_by_claim}
        return frozenset(granted or self._policy.default_roles)

    def allows(self, identity: Identity, action: Action) -> bool:
        return any(action in self._actions_by_role[role] for role in self.roles_of(identity))

    def require(self, identity: Identity, action: Action) -> None:
        """AuthorizationError (403) unless the caller's roles grant `action`."""
        if not self.allows(identity, action):
            raise AuthorizationError("action not permitted")

    def widens(self, old: DocAttributes, new: DocAttributes) -> bool:
        """True when some caller who cannot read `old` could read `new` (a change that exposes the
        document to someone new): a lower classification, a dropped or different department or
        region, or a gate tag removed. Only dimensions the policy has a rule for count.
        """
        for rule in self._policy.rules:
            if isinstance(rule, ClassificationCeiling):
                if new.classification.rank < old.classification.rank:
                    return True
            elif isinstance(rule, AttributeScope):
                before, after = _scope_value(old, rule.document), _scope_value(new, rule.document)
                if before is not None and after != before:
                    return True
            elif isinstance(rule, TagGate):
                gates = frozenset(rule.gates)
                if (old.tags & gates) - (new.tags & gates):
                    return True
        return False


def _scope_value(doc: DocAttributes, column: str) -> str | None:
    return doc.department if column == "department" else doc.region
