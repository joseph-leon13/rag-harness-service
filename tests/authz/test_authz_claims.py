"""Which JWT claim shapes the API accepts or rejects today, over HTTP.

`tests/api/test_api_auth.py` already pins garbage credentials, expiry, a wrong signature, a missing
tenant claim and header spoofing. This module adds the claim-level shapes it leaves open: malformed
`roles`, unknown or mistyped `clearance`, malformed identifiers, a missing `exp`, the clock leeway,
unknown extra claims, and the attribute claims (department, region, tags): absent means no
attributes, a malformed value is rejected, and any other unknown claim is ignored.

A rejection is always the same 401 `UNAUTHENTICATED` with no hint about which claim was wrong.
"""

import time
from typing import Any

import jwt
import pytest

from tests.api.apihelpers import ApiRig
from tests.api.conftest import RigFactory, make_rig  # noqa: F401  (fixture reused; no conftest here)
from tests.fakes import TEST_JWT_SECRET

FLAGS_URL = "/api/v1/flags"
FAR_FUTURE = 4_102_444_800


class ExpiresIn(int):
    """An `exp` offset in seconds from the moment the token is built, not from import time."""


@pytest.fixture
async def rig(make_rig: RigFactory) -> ApiRig:  # noqa: F811
    return await make_rig()


def make_claims(**overrides: Any) -> dict[str, Any]:
    """A valid claim set; an override of `...` (Ellipsis) removes the claim."""
    claims: dict[str, Any] = {
        "sub": "user-1",
        "tenant_id": "tenant-a",
        "clearance": "internal",
        "roles": [],
        "exp": int(time.time()) + 3600,
    }
    for name, value in overrides.items():
        if value is ...:
            claims.pop(name, None)
        elif isinstance(value, ExpiresIn):
            claims[name] = int(time.time()) + int(value)
        else:
            claims[name] = value
    return claims


async def call(rig: ApiRig, claims: dict[str, Any], *, algorithm: str = "HS256"):
    token = jwt.encode(claims, TEST_JWT_SECRET, algorithm=algorithm)
    return await rig.client.get(FLAGS_URL, headers={"Authorization": f"Bearer {token}"})


def assert_rejected(response) -> None:
    assert response.status_code == 401
    body = response.json()
    assert body["error"]["code"] == "UNAUTHENTICATED"
    assert body["error"]["message"] == "invalid token"  # never says which claim was wrong


REJECTED_SHAPES = {
    "roles_string": {"roles": "admin"},
    "roles_dict": {"roles": {"admin": True}},
    "roles_number": {"roles": 7},
    "roles_null": {"roles": None},
    "roles_with_number": {"roles": ["admin", 1]},
    "roles_with_null": {"roles": [None]},
    "roles_with_nested_list": {"roles": [["admin"]]},
    "roles_with_nul_byte": {"roles": ["ad\x00min"]},
    "clearance_unknown": {"clearance": "top-secret"},
    "clearance_wrong_case": {"clearance": "Internal"},
    "clearance_empty": {"clearance": ""},
    "clearance_number": {"clearance": 2},
    "clearance_list": {"clearance": ["internal"]},
    "tenant_number": {"tenant_id": 7},
    "tenant_list": {"tenant_id": ["tenant-a"]},
    "tenant_with_separator": {"tenant_id": "tenant:a"},
    "tenant_empty": {"tenant_id": ""},
    "tenant_too_long": {"tenant_id": "t" * 65},
    "sub_number": {"sub": 7},
    "sub_empty": {"sub": ""},
    "sub_with_nul_byte": {"sub": "u\x00ser"},
    "missing_exp": {"exp": ...},
    "missing_sub": {"sub": ...},
    "missing_clearance": {"clearance": ...},
    "expired_beyond_leeway": {"exp": ExpiresIn(-3600)},
    # department, region and tags are optional claims; present but malformed means 401
    "department_number": {"department": 7},
    "department_null": {"department": None},
    "department_empty": {"department": ""},
    "department_bad_value": {"department": "Finance"},
    "department_list_with_number": {"department": ["a", 1]},
    "region_null": {"region": None},
    "region_dict": {"region": {"eu": True}},
    "tags_string": {"tags": "not-a-list"},
    "tags_null": {"tags": None},
    "tags_with_number": {"tags": ["a", 3]},
    "tags_bad_value": {"tags": ["has space"]},
    "tags_too_many": {"tags": [f"t{i}" for i in range(33)]},
}


@pytest.mark.parametrize("overrides", REJECTED_SHAPES.values(), ids=REJECTED_SHAPES.keys())
async def test_malformed_claim_shape_is_401(rig: ApiRig, overrides: dict[str, Any]) -> None:
    assert_rejected(await call(rig, make_claims(**overrides)))


async def test_token_signed_with_another_algorithm_is_401(rig: ApiRig) -> None:
    assert_rejected(await call(rig, make_claims(), algorithm="HS512"))


async def test_unsigned_token_is_401(rig: ApiRig) -> None:
    token = jwt.encode(make_claims(), key=None, algorithm="none")
    response = await rig.client.get(FLAGS_URL, headers={"Authorization": f"Bearer {token}"})
    assert_rejected(response)


ACCEPTED_SHAPES = {
    "baseline": {},
    "empty_roles": {"roles": []},
    "missing_roles_claim": {"roles": ...},
    "duplicate_roles": {"roles": ["admin", "admin"]},
    "unknown_role_name": {"roles": ["not-a-real-role"]},
    "lowest_clearance": {"clearance": "public"},
    "highest_clearance": {"clearance": "restricted"},
    "expired_within_leeway": {"exp": ExpiresIn(-10)},
    "numeric_looking_tenant": {"tenant_id": "123"},
    "max_length_tenant": {"tenant_id": "t" * 64},
}


@pytest.mark.parametrize("overrides", ACCEPTED_SHAPES.values(), ids=ACCEPTED_SHAPES.keys())
async def test_accepted_claim_shape_is_200(rig: ApiRig, overrides: dict[str, Any]) -> None:
    response = await call(rig, make_claims(**overrides))
    assert response.status_code == 200, response.text


@pytest.mark.parametrize(
    "extra",
    [
        {"department": "finance"},
        {"region": "eu"},
        {"tags": ["a", "b"]},
        {"iat": 1, "nbf": 1, "jti": "x", "custom": {"nested": [1, 2]}},
    ],
    ids=["department", "region", "tags", "registered_and_custom"],
)
async def test_unknown_extra_claims_are_ignored(rig: ApiRig, extra: dict[str, Any]) -> None:
    response = await call(rig, make_claims(**extra))
    assert response.status_code == 200, response.text


async def test_unknown_claims_do_not_change_what_the_identity_can_do(rig: ApiRig) -> None:
    """A department claim grants nothing today: an internal caller cannot upload restricted."""
    claims = make_claims(department="security", region="eu", tags=["restricted"])
    token = jwt.encode(claims, TEST_JWT_SECRET, algorithm="HS256")
    response = await rig.ingest(
        b"secret text",
        headers={"Authorization": f"Bearer {token}"},
        classification="restricted",
    )
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "CLASSIFICATION_EXCEEDS_CLEARANCE"


async def test_clearance_is_the_maximum_level_not_a_set(rig: ApiRig) -> None:
    """One clearance value governs every lower level: a confidential token reads internal data."""
    owner = {"Authorization": "Bearer " + jwt.encode(make_claims(), TEST_JWT_SECRET, "HS256")}
    doc_id = await rig.seed(b"internal body", headers=owner)
    higher = make_claims(clearance="confidential")
    token = jwt.encode(higher, TEST_JWT_SECRET, algorithm="HS256")
    response = await rig.client.get(
        f"/api/v1/rag/documents/{doc_id}", headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == 200, response.text
