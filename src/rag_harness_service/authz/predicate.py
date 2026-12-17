"""The compiled visibility predicate: pure, no I/O, one tree with two evaluators.

A policy is known when the service starts; a principal is known when a request arrives. Compiling is
partial evaluation at the principal: every rule collapses to a test over document columns only, with
the principal's values held as constants. The same nodes then produce

- `matches(doc)`, the in-memory evaluator, and
- `sql(alias)`, the SQL fragment,

so the memory backend, the Postgres backend and the verify stage cannot disagree about a rule.

The SQL TEXT is a function of the policy only, never of the principal: no clause is dropped for a
principal, and no principal value is spliced into text. The principal contributes array parameters
only. Column names come from `SQL_COLUMNS`, a hard-coded whitelist, never from the policy file.
"""

import re
from dataclasses import dataclass
from typing import Final, Protocol

from rag_harness_service.authz.schema import (
    SCOPE_COLUMNS,
    AttributeScope,
    ClassificationCeiling,
    Rule,
    TagGate,
)
from rag_harness_service.core.security.identity import (
    Classification,
    Identity,
    check_attribute_values,
)

# The only identifiers the emitter writes after an alias.
SQL_COLUMNS: Final = frozenset({"classification", "department", "region", "tags"})
_ALIAS_RE: Final = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


@dataclass(frozen=True, slots=True)
class DocAttributes:
    """What the policy can see of a document: its classification and its attributes."""

    classification: Classification
    department: str | None = None
    region: str | None = None
    tags: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "tags", frozenset(self.tags))
        check_attribute_values(
            [v for v in (self.department, self.region) if v is not None], what="attribute"
        )
        check_attribute_values(self.tags, what="tag")


@dataclass(frozen=True, slots=True)
class SqlFragment:
    """A parameterised boolean SQL expression: `%(name)s` placeholders and their values."""

    text: str
    params: dict[str, list[str]]


class Node(Protocol):
    def matches(self, doc: DocAttributes) -> bool: ...

    def sql(self, alias: str) -> SqlFragment: ...


def _column(alias: str, name: str) -> str:
    if not _ALIAS_RE.fullmatch(alias):
        raise ValueError(f"invalid SQL alias {alias!r}")
    if name not in SQL_COLUMNS:
        raise ValueError(f"column {name!r} is not a whitelisted document column")
    return f"{alias}.{name}"


@dataclass(frozen=True, slots=True)
class ClassificationIn:
    allowed: tuple[str, ...]

    def matches(self, doc: DocAttributes) -> bool:
        return doc.classification.value in self.allowed

    def sql(self, alias: str) -> SqlFragment:
        return SqlFragment(
            f"{_column(alias, 'classification')} = ANY(%(scope_clearance)s::text[])",
            {"scope_clearance": list(self.allowed)},
        )


@dataclass(frozen=True, slots=True)
class ScopeMatch:
    """A document with no value in `column` is visible to everyone; otherwise to holders of it."""

    column: str
    held: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.column not in SCOPE_COLUMNS:
            raise ValueError(f"column {self.column!r} is not a scope column")

    def matches(self, doc: DocAttributes) -> bool:
        value = getattr(doc, self.column)
        return value is None or value in self.held

    def sql(self, alias: str) -> SqlFragment:
        column = _column(alias, self.column)
        name = f"scope_{self.column}"
        return SqlFragment(
            f"({column} IS NULL OR {column} = ANY(%({name})s::text[]))", {name: list(self.held)}
        )


@dataclass(frozen=True, slots=True)
class TagsDisjoint:
    """No tag of the document is one the principal lacks and the policy gates."""

    denied: tuple[str, ...]

    def matches(self, doc: DocAttributes) -> bool:
        return not (doc.tags & set(self.denied))

    def sql(self, alias: str) -> SqlFragment:
        return SqlFragment(
            f"NOT ({_column(alias, 'tags')} && %(scope_denied_tags)s::text[])",
            {"scope_denied_tags": list(self.denied)},
        )


@dataclass(frozen=True, slots=True)
class All:
    parts: tuple[Node, ...]

    def matches(self, doc: DocAttributes) -> bool:
        return all(part.matches(doc) for part in self.parts)

    def sql(self, alias: str) -> SqlFragment:
        fragments = [part.sql(alias) for part in self.parts]
        params: dict[str, list[str]] = {}
        for fragment in fragments:
            params.update(fragment.params)
        return SqlFragment(" AND ".join(f.text for f in fragments), params)


def compile_rules(rules: tuple[Rule, ...], identity: Identity) -> All:
    """Partially evaluate `rules` at `identity`. Depends on the principal's clearance and
    attributes only; roles never enter."""
    parts: list[Node] = []
    for rule in rules:
        if isinstance(rule, ClassificationCeiling):
            allowed = tuple(c.value for c in Classification if c.rank <= identity.clearance.rank)
            parts.append(ClassificationIn(allowed))
        elif isinstance(rule, AttributeScope):
            held = getattr(identity, rule.principal)
            parts.append(ScopeMatch(rule.document, tuple(sorted(held))))
        elif isinstance(rule, TagGate):
            denied = frozenset(rule.gates) - identity.tags
            parts.append(TagsDisjoint(tuple(sorted(denied))))
    return All(tuple(parts))
