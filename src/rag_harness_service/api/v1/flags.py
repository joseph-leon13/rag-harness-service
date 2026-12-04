"""Feature-flag endpoints. Reading needs a valid token; toggling needs the admin role."""

from typing import Annotated

from fastapi import APIRouter, Depends

from rag_harness_service.api.deps import (
    AdminIdentity,
    get_flags,
    get_identity,
    get_settings_dep,
)
from rag_harness_service.core.config import Settings
from rag_harness_service.core.flags import FeatureFlags
from rag_harness_service.core.text import StorableText
from rag_harness_service.schemas.common import FlagsResponse, FlagUpdateRequest

router = APIRouter(prefix="/flags", tags=["flags"], dependencies=[Depends(get_identity)])


@router.get("")
async def list_flags(flags: Annotated[FeatureFlags, Depends(get_flags)]) -> FlagsResponse:
    return FlagsResponse(flags=await flags.snapshot())


@router.put("/{name}")
async def set_flag(
    name: StorableText,
    body: FlagUpdateRequest,
    identity: AdminIdentity,
    flags: Annotated[FeatureFlags, Depends(get_flags)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> FlagsResponse:
    updated = await flags.set_flag(identity, name, body.enabled, admin_role=settings.admin_role)
    return FlagsResponse(flags=updated)
