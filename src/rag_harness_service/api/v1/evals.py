"""Evaluation endpoint (needs the eval.run action)."""

from typing import Annotated

from fastapi import APIRouter, Depends

from rag_harness_service.api.deps import get_eval_service, get_identity, require_action
from rag_harness_service.authz.actions import Action
from rag_harness_service.core.security.identity import Identity
from rag_harness_service.schemas.evals import EvalRunRequest, EvalRunResponse
from rag_harness_service.services.eval import EvalService

router = APIRouter(prefix="/evals", tags=["evals"], dependencies=[Depends(get_identity)])

EvalRunner = Annotated[Identity, Depends(require_action(Action.EVAL_RUN))]


@router.post("/run")
async def run_eval(
    body: EvalRunRequest,
    identity: EvalRunner,
    service: Annotated[EvalService, Depends(get_eval_service)],
) -> EvalRunResponse:
    return await service.run(identity, body)
