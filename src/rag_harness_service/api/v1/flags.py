"""Feature-flag endpoints. Reading needs flags.read; toggling needs the platform flags.write."""

from typing import Annotated

from fastapi import APIRouter, Depends

from rag_harness_service.api.deps import get_flags, get_identity, require_action
from rag_harness_service.authz.actions import Action
from rag_harness_service.core.flags import FeatureFlags
from rag_harness_service.core.security.identity import Identity
from rag_harness_service.core.text import StorableText
from rag_harness_service.schemas.common import FlagsResponse, FlagUpdateRequest

router = APIRouter(prefix="/flags", tags=["flags"], dependencies=[Depends(get_identity)])


@router.get("")
async def list_flags(
    identity: Annotated[Identity, Depends(require_action(Action.FLAGS_READ))],
    flags: Annotated[FeatureFlags, Depends(get_flags)],
) -> FlagsResponse:
    return FlagsResponse(flags=await flags.snapshot())


@router.put("/{name}")
async def set_flag(
    name: StorableText,
    body: FlagUpdateRequest,
    identity: Annotated[Identity, Depends(require_action(Action.FLAGS_WRITE))],
    flags: Annotated[FeatureFlags, Depends(get_flags)],
) -> FlagsResponse:
    updated = await flags.set_flag(identity, name, body.enabled)
    return FlagsResponse(flags=updated)
