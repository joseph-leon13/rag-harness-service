"""Authenticated identity. Never built from request headers; only from a verified token."""

import re
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from rag_harness_service.core.text import NUL


class Classification(StrEnum):
    """Ordered lowest -> highest; declaration order is load-bearing (rank)."""

    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"

    @property
    def rank(self) -> int:
        return list(Classification).index(self)


TENANT_ID_RE: Final = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
)  # no ':' (thread-key separator)


# One attribute value (a department, a region or a tag), on a document or in a token claim.
ATTRIBUTE_VALUE_RE: Final = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
MAX_ATTRIBUTE_VALUES: Final = 32


def check_attribute_values(values: Iterable[str], *, what: str) -> None:
    """ValueError unless every value is a well-formed attribute value and there are at most 32."""
    if isinstance(values, str):  # a bare str would be read character by character
        raise ValueError(f"invalid {what} value")
    count = 0
    for value in values:
        count += 1
        if not isinstance(value, str) or not ATTRIBUTE_VALUE_RE.fullmatch(value):
            raise ValueError(f"invalid {what} value")
    if count > MAX_ATTRIBUTE_VALUES:
        raise ValueError(f"too many {what} values")


@dataclass(frozen=True, slots=True)
class Identity:
    """Who is asking. `departments`, `regions` and `tags` are the principal's attributes; they come
    from optional token claims and are empty when the token carries none (today's behaviour)."""

    tenant_id: str
    user_id: str
    clearance: Classification
    roles: frozenset[str] = frozenset()
    departments: frozenset[str] = frozenset()
    regions: frozenset[str] = frozenset()
    tags: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not TENANT_ID_RE.fullmatch(self.tenant_id):
            raise ValueError("invalid tenant_id")
        if not self.user_id:
            raise ValueError("empty user_id")
        if NUL in self.user_id or any(NUL in role for role in self.roles):
            raise ValueError("identity claims must not contain NUL")  # unstorable: never a 500
        check_attribute_values(self.departments, what="department")
        check_attribute_values(self.regions, what="region")
        check_attribute_values(self.tags, what="tag")

    def can_access(self, classification: Classification) -> bool:
        return classification.rank <= self.clearance.rank

    def readable_classifications(self) -> frozenset[Classification]:
        return frozenset(c for c in Classification if self.can_access(c))

    def has_role(self, role: str) -> bool:
        return role in self.roles


class IdentityProvider(ABC):
    """Token -> Identity. HS256 now; an OIDC/JWKS provider implements the same method later.

    Claims contract: sub (user_id), tenant_id, clearance (one Classification value, the
    maximum level), roles (list[str]), exp (required); aud/iss checked when configured. Optional:
    department and region (a string or a list of strings) and tags (a list of strings); a malformed
    one is refused, an absent one means "none".
    """

    @abstractmethod
    async def authenticate(self, bearer_token: str) -> Identity:
        """Raise AuthenticationError on ANY failure; never leak why in the message."""
