"""Identity providers. HS256 for dev; an OIDC/JWKS provider can implement IdentityProvider later."""

from datetime import UTC, datetime
from typing import Any

import jwt

from rag_harness_service.core.config import Settings
from rag_harness_service.core.exceptions import AuthenticationError, ConfigurationError
from rag_harness_service.core.security.identity import (
    Classification,
    Identity,
    IdentityProvider,
)

_INVALID = "invalid token"


def principal_attributes_from_claims(claims: dict[str, Any]) -> dict[str, frozenset[str]]:
    """The one place a token's department, region and tags claims become principal attributes.

    A table-backed source can replace this function without touching the policy engine. Absent
    claims mean "no attributes". TypeError on a malformed claim (Identity raises ValueError on a
    malformed value); the provider maps both to 401.
    """
    return {
        "departments": _attribute_claim(claims, "department", allow_scalar=True),
        "regions": _attribute_claim(claims, "region", allow_scalar=True),
        "tags": _attribute_claim(claims, "tags", allow_scalar=False),
    }


def _attribute_claim(claims: dict[str, Any], name: str, *, allow_scalar: bool) -> frozenset[str]:
    if name not in claims:
        return frozenset()
    value = claims[name]
    if allow_scalar and isinstance(value, str):
        return frozenset({value})
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise TypeError(f"{name} must be a list of str")
    return frozenset(value)


# The latest instant a datetime can hold; an absurd `exp` is clamped to it rather than refused, so a
# token that was valid before the expiry was recorded stays valid.
_LATEST_EXPIRY = datetime.max.replace(tzinfo=UTC)


def _expiry_from_claims(claims: dict[str, Any]) -> datetime:
    try:
        return datetime.fromtimestamp(claims["exp"], UTC)
    except (OverflowError, OSError, ValueError):
        return _LATEST_EXPIRY


class HS256IdentityProvider(IdentityProvider):
    def __init__(
        self,
        secret: str,
        *,
        audience: str | None = None,
        issuer: str | None = None,
        leeway_s: int = 30,
    ) -> None:
        if not secret:
            raise ConfigurationError("HS256 provider requires a non-empty secret")
        self._secret = secret
        self._audience = audience
        self._issuer = issuer
        self._leeway_s = leeway_s
        required = ["exp", "sub", "tenant_id", "clearance"]
        if audience:
            required.append("aud")
        if issuer:
            required.append("iss")
        self._required = required

    async def authenticate(self, bearer_token: str) -> Identity:
        try:
            claims = jwt.decode(
                bearer_token,
                self._secret,
                algorithms=["HS256"],
                audience=self._audience,
                issuer=self._issuer,
                leeway=self._leeway_s,
                options={"require": self._required},
            )
            return self._identity_from_claims(claims)
        except (jwt.PyJWTError, ValueError, TypeError):
            raise AuthenticationError(_INVALID) from None

    @staticmethod
    def _identity_from_claims(claims: dict[str, Any]) -> Identity:
        user_id, tenant_id, clearance = claims["sub"], claims["tenant_id"], claims["clearance"]
        roles = claims.get("roles", [])
        if not all(isinstance(v, str) for v in (user_id, tenant_id, clearance)):
            raise TypeError("claim types")
        if not isinstance(roles, list) or not all(isinstance(r, str) for r in roles):
            raise TypeError("roles must be a list of str")
        return Identity(
            tenant_id=tenant_id,
            user_id=user_id,
            clearance=Classification(clearance),  # ValueError if unknown
            roles=frozenset(roles),
            expires_at=_expiry_from_claims(claims),
            **principal_attributes_from_claims(claims),
        )


class UnconfiguredIdentityProvider(IdentityProvider):
    """Development with no secret: every token is refused. There is no fallback secret."""

    async def authenticate(self, bearer_token: str) -> Identity:
        raise AuthenticationError("token verification not configured")


def build_identity_provider(settings: Settings) -> IdentityProvider:
    secret = settings.jwt_secret.get_secret_value() if settings.jwt_secret else ""
    if not secret:
        return UnconfiguredIdentityProvider()
    return HS256IdentityProvider(
        secret,
        audience=settings.jwt_audience,
        issuer=settings.jwt_issuer,
        leeway_s=settings.jwt_leeway_seconds,
    )
