"""Fixtures for the authorization gap tests.

tests/authz has no conftest of its own, so the API app-rig factory is imported from the API
conftest and the single-rig fixture is defined here; test modules re-bind both by name.
"""

import pytest

from tests.api.apihelpers import ApiRig
from tests.api.conftest import RigFactory
from tests.api.conftest import make_rig as make_rig  # reuse the API rig factory as-is


@pytest.fixture
async def rig(make_rig: RigFactory) -> ApiRig:  # noqa: F811
    return await make_rig()
