import time

import jwt
import pytest

from rag_harness_service.core.exceptions import AuthenticationError
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.core.security.providers import (
    HS256IdentityProvider,
    build_identity_provider,
)
from tests.fakes import TEST_JWT_SECRET, make_settings, mint_token


@pytest.fixture
def provider():
    return HS256IdentityProvider(TEST_JWT_SECRET, audience=None, issuer=None, leeway_s=0)


async def test_valid_token(provider):
    identity = await provider.authenticate(mint_token(roles=["admin"], clearance="restricted"))
    assert identity.tenant_id == "tenant-a"
    assert identity.user_id == "user-1"
    assert identity.clearance is Classification.RESTRICTED
    assert identity.has_role("admin")


async def test_expired(provider):
    with pytest.raises(AuthenticationError, match="invalid token"):
        await provider.authenticate(mint_token(expires_in=-10))


async def test_wrong_signature(provider):
    with pytest.raises(AuthenticationError):
        await provider.authenticate(mint_token(secret="y" * 40))


async def test_alg_none(provider):
    token = jwt.encode(
        {"sub": "u", "tenant_id": "t", "clearance": "public", "exp": int(time.time()) + 60},
        key=None,
        algorithm="none",
    )
    with pytest.raises(AuthenticationError):
        await provider.authenticate(token)


@pytest.mark.parametrize("missing", ["sub", "tenant_id", "clearance", "exp"])
async def test_missing_required_claim(provider, missing):
    claims = {
        "sub": "u",
        "tenant_id": "t",
        "clearance": "public",
        "exp": int(time.time()) + 60,
    }
    del claims[missing]
    with pytest.raises(AuthenticationError):
        await provider.authenticate(jwt.encode(claims, TEST_JWT_SECRET, algorithm="HS256"))


async def test_unknown_clearance(provider):
    with pytest.raises(AuthenticationError):
        await provider.authenticate(mint_token(clearance="top-secret"))


@pytest.mark.parametrize("tenant", ["a:b", "", "-lead", "x" * 65])
async def test_bad_tenant_id(provider, tenant):
    with pytest.raises(AuthenticationError):
        await provider.authenticate(mint_token(tenant_id=tenant))


@pytest.mark.parametrize("roles", ["admin", [1], {"a": 1}])
async def test_roles_must_be_list_of_str(provider, roles):
    claims = {
        "sub": "u",
        "tenant_id": "t",
        "clearance": "public",
        "roles": roles,  # mint_token would coerce via list(); encode the raw claim instead
        "exp": int(time.time()) + 60,
    }
    token = jwt.encode(claims, TEST_JWT_SECRET, algorithm="HS256")
    with pytest.raises(AuthenticationError):
        await provider.authenticate(token)


async def test_non_string_sub_rejected(provider):
    with pytest.raises(AuthenticationError):
        await provider.authenticate(mint_token(user_id=123))


@pytest.mark.parametrize("token", ["", "garbage", "a.b.c"])
async def test_garbage_tokens(provider, token):
    with pytest.raises(AuthenticationError):
        await provider.authenticate(token)


async def test_audience_and_issuer_enforced():
    p = HS256IdentityProvider(TEST_JWT_SECRET, audience="svc", issuer="idp", leeway_s=0)
    ok = await p.authenticate(mint_token(aud="svc", iss="idp"))
    assert ok.user_id == "user-1"
    with pytest.raises(AuthenticationError):
        await p.authenticate(mint_token())  # aud/iss missing
    with pytest.raises(AuthenticationError):
        await p.authenticate(mint_token(aud="other", iss="idp"))


async def test_unconfigured_audience_rejects_token_carrying_aud(provider):
    with pytest.raises(AuthenticationError):
        await provider.authenticate(mint_token(aud="svc"))


async def test_empty_secret_dev_provider_always_401():
    p = build_identity_provider(make_settings(jwt_secret=""))
    with pytest.raises(AuthenticationError, match="token verification not configured"):
        await p.authenticate(mint_token())


async def test_built_provider_accepts_valid_token_with_settings_secret():
    p = build_identity_provider(make_settings())
    assert (await p.authenticate(mint_token())).tenant_id == "tenant-a"
