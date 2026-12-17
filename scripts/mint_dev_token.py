"""Mint an HS256 bearer token for local development.

    uv run python scripts/mint_dev_token.py --tenant tenant-a --user alice \
        --clearance internal --roles admin

The secret comes from JWT_SECRET (environment or .env), the same source the service uses; there
is no built-in fallback. Refuses when the service is configured for staging or production.
Prints only the token, so it composes: `-H "Authorization: Bearer $(uv run python ...)"`.
"""

import argparse
import sys
import time
from collections.abc import Sequence

import jwt

from rag_harness_service.core.config import Environment, Settings
from rag_harness_service.core.security.identity import Classification


def mint(
    settings: Settings,
    *,
    tenant_id: str,
    user_id: str,
    clearance: Classification,
    roles: Sequence[str],
    ttl_seconds: int,
    departments: Sequence[str] = (),
    regions: Sequence[str] = (),
    tags: Sequence[str] = (),
) -> str:
    if settings.environment is not Environment.DEVELOPMENT:
        raise SystemExit("refusing to mint tokens outside ENVIRONMENT=development")
    if settings.jwt_secret is None or not settings.jwt_secret.get_secret_value():
        raise SystemExit("JWT_SECRET is not set; set it in the environment or .env")
    now = int(time.time())
    claims: dict[str, object] = {
        "sub": user_id,
        "tenant_id": tenant_id,
        "clearance": clearance.value,
        "roles": list(roles),
        "iat": now,
        "exp": now + ttl_seconds,
    }
    if departments:
        claims["department"] = list(departments)
    if regions:
        claims["region"] = list(regions)
    if tags:
        claims["tags"] = list(tags)
    if settings.jwt_audience:
        claims["aud"] = settings.jwt_audience
    if settings.jwt_issuer:
        claims["iss"] = settings.jwt_issuer
    return jwt.encode(claims, settings.jwt_secret.get_secret_value(), algorithm="HS256")


def _split(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tenant", required=True)
    parser.add_argument("--user", required=True)
    parser.add_argument(
        "--clearance",
        type=Classification,
        choices=list(Classification),
        default=Classification.INTERNAL,
    )
    parser.add_argument("--roles", default="", help="comma-separated, for example: admin")
    parser.add_argument("--departments", default="", help="comma-separated attribute claim")
    parser.add_argument("--regions", default="", help="comma-separated attribute claim")
    parser.add_argument("--tags", default="", help="comma-separated attribute claim")
    parser.add_argument("--ttl", type=int, default=3600, help="lifetime in seconds")
    args = parser.parse_args(argv)
    roles = _split(args.roles)
    token = mint(
        Settings(),
        tenant_id=args.tenant,
        user_id=args.user,
        clearance=args.clearance,
        roles=roles,
        ttl_seconds=args.ttl,
        departments=_split(args.departments),
        regions=_split(args.regions),
        tags=_split(args.tags),
    )
    sys.stdout.write(token + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
