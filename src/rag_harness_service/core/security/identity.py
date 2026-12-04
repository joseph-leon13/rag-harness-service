"""Authenticated identity. Never built from request headers; only from a verified token."""

import re
from abc import ABC, abstractmethod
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


@dataclass(frozen=True, slots=True)
class Identity:
    tenant_id: str
    user_id: str
    clearance: Classification
    roles: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not TENANT_ID_RE.fullmatch(self.tenant_id):
            raise ValueError("invalid tenant_id")
        if not self.user_id:
            raise ValueError("empty user_id")
        if NUL in self.user_id or any(NUL in role for role in self.roles):
            raise ValueError("identity claims must not contain NUL")  # unstorable: never a 500

    def can_access(self, classification: Classification) -> bool:
        return classification.rank <= self.clearance.rank

    def readable_classifications(self) -> frozenset[Classification]:
        return frozenset(c for c in Classification if self.can_access(c))

    def has_role(self, role: str) -> bool:
        return role in self.roles


class IdentityProvider(ABC):
    """Token -> Identity. HS256 now; an OIDC/JWKS provider implements the same method later.

    Claims contract: sub (user_id), tenant_id, clearance (one Classification value, the
    maximum level), roles (list[str]), exp (required); aud/iss checked when configured.
    """

    @abstractmethod
    async def authenticate(self, bearer_token: str) -> Identity:
        """Raise AuthenticationError on ANY failure; never leak why in the message."""
