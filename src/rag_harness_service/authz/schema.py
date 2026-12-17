"""The policy document: a role table and an ordered list of visibility rules.

The vocabulary is closed on purpose. Three rule kinds, all ANDed together: there is no OR, no deny,
no override and no ownership grant. A rule can name only the document columns and the principal
attributes listed below; anything else is a validation error, so a policy file can never make the
SQL emitter touch a column the code did not whitelist.
"""

from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from rag_harness_service.authz.actions import Action, ActionScope
from rag_harness_service.core.security.identity import ATTRIBUTE_VALUE_RE

# The document columns an attribute rule may test, and the principal attribute each one is held in.
SCOPE_COLUMNS: Final[dict[str, str]] = {"department": "departments", "region": "regions"}

RuleId = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]{0,31}$")]
RoleName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,31}$")]
GateTag = Annotated[str, StringConstraints(pattern=ATTRIBUTE_VALUE_RE.pattern)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RoleSpec(_Strict):
    extends: tuple[RoleName, ...] = ()
    actions: tuple[Action, ...] = ()
    platform: bool = False  # only a platform role may hold a platform-scope action


class ClassificationCeiling(_Strict):
    """document.classification <= principal.clearance. Exactly one per policy."""

    id: RuleId
    kind: Literal["classification_ceiling"]


class AttributeScope(_Strict):
    """A document with no value is visible to all; otherwise only to principals holding it."""

    id: RuleId
    kind: Literal["attribute_scope"]
    document: Literal["department", "region"]
    principal: Literal["departments", "regions"]


class TagGate(_Strict):
    """For each gate tag a document carries, the principal must hold that tag."""

    id: RuleId
    kind: Literal["tag_gate"]
    gates: Annotated[tuple[GateTag, ...], Field(min_length=1, max_length=32)]
    principal: Literal["tags"]


Rule = Annotated[ClassificationCeiling | AttributeScope | TagGate, Field(discriminator="kind")]


def effective_actions(roles: dict[str, RoleSpec]) -> dict[str, frozenset[Action]]:
    """Every role's actions with `extends` resolved. ValueError on an unknown parent or a cycle."""
    resolved: dict[str, frozenset[Action]] = {}

    def resolve(name: str, trail: tuple[str, ...]) -> frozenset[Action]:
        if name in resolved:
            return resolved[name]
        if name in trail:
            raise ValueError(f"role inheritance cycle: {' -> '.join((*trail, name))}")
        spec = roles.get(name)
        if spec is None:
            raise ValueError(f"role {trail[-1]!r} extends unknown role {name!r}")
        actions = set(spec.actions)
        for parent in spec.extends:
            actions |= resolve(parent, (*trail, name))
        resolved[name] = frozenset(actions)
        return resolved[name]

    for role_name in roles:
        resolve(role_name, ())
    return resolved


class Policy(_Strict):
    version: Literal[1]
    default_roles: tuple[RoleName, ...] = ()
    roles: dict[RoleName, RoleSpec]
    rules: Annotated[tuple[Rule, ...], Field(min_length=1, max_length=16)]

    @model_validator(mode="after")
    def _check_invariants(self) -> "Policy":
        self._check_rules()
        self._check_roles()
        return self

    def _check_rules(self) -> None:
        ids = [rule.id for rule in self.rules]
        if len(set(ids)) != len(ids):
            raise ValueError("rule ids must be unique")
        ceilings = [r for r in self.rules if isinstance(r, ClassificationCeiling)]
        if len(ceilings) != 1:
            raise ValueError(
                f"exactly one classification_ceiling rule is required, found {len(ceilings)}"
            )
        scoped = [r.document for r in self.rules if isinstance(r, AttributeScope)]
        if len(set(scoped)) != len(scoped):
            raise ValueError("at most one attribute_scope rule per document column")
        if sum(isinstance(r, TagGate) for r in self.rules) > 1:
            raise ValueError("at most one tag_gate rule")
        for rule in self.rules:
            if isinstance(rule, AttributeScope) and SCOPE_COLUMNS[rule.document] != rule.principal:
                raise ValueError(
                    f"rule {rule.id!r}: document {rule.document!r} is matched against the "
                    f"principal's {SCOPE_COLUMNS[rule.document]!r}, not {rule.principal!r}"
                )

    def _check_roles(self) -> None:
        actions = effective_actions(self.roles)
        for name, held in actions.items():
            platform_actions = sorted(a.value for a in held if a.scope is ActionScope.PLATFORM)
            if platform_actions and not self.roles[name].platform:
                raise ValueError(
                    f"role {name!r} holds platform action(s) {platform_actions} but is not "
                    "marked platform"
                )
        for name in self.default_roles:
            if name not in self.roles:
                raise ValueError(f"default role {name!r} is not defined")
            if self.roles[name].platform:
                raise ValueError(f"default role {name!r} is a platform role")
