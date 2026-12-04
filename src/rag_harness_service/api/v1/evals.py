"""Evaluation endpoint (admin only)."""

from typing import Annotated

from fastapi import APIRouter, Depends

from rag_harness_service.api.deps import AdminIdentity, get_eval_service, get_identity
from rag_harness_service.schemas.evals import EvalRunRequest, EvalRunResponse
from rag_harness_service.services.eval import EvalService

router = APIRouter(prefix="/evals", tags=["evals"], dependencies=[Depends(get_identity)])


@router.post("/run")
async def run_eval(
    body: EvalRunRequest,
    identity: AdminIdentity,
    service: Annotated[EvalService, Depends(get_eval_service)],
) -> EvalRunResponse:
    return await service.run(identity, body)
