"""Identity providers. HS256 for dev; an OIDC/JWKS provider can implement IdentityProvider later."""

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
