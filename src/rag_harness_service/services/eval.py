"""Evaluation runs: retrieval-only metrics (no LLM) and full runs with an optional LLM judge.

Eval never writes to the eval dataset and never pauses for human approval: every sample runs on
its own fresh thread with HITL forced off.
"""

import json
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Final
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from rag_harness_service.core.config import Settings
from rag_harness_service.core.exceptions import (
    ConfigurationError,
    InvalidRequestError,
    LimitExceededError,
    UnknownModelAliasError,
)
from rag_harness_service.core.flags import FeatureFlags, FlagName
from rag_harness_service.core.safety import redact_pii
from rag_harness_service.core.security.identity import Identity
from rag_harness_service.evals.metrics.ranking import (
    precision_recall_doc_level as retrieval_precision_recall,
)
from rag_harness_service.gateway.types import ModelProvider
from rag_harness_service.schemas.evals import (
    EvalRunRequest,
    EvalRunResponse,
    EvalSample,
    EvalSampleResult,
)
from rag_harness_service.schemas.rag import QueryRequest
from rag_harness_service.services.contracts import RagServiceProtocol

logger = logging.getLogger(__name__)

JUDGE_PROMPT_PATH: Final = (
    Path(__file__).resolve().parents[1] / "harness" / "prompts" / "eval_judge.md"
)
MIN_JUDGE_SCORE: Final = 1.0
MAX_JUDGE_SCORE: Final = 5.0
_JSON_OBJECT_RE: Final = re.compile(r"\{[^{}]*\}", re.DOTALL)


@lru_cache(maxsize=1)
def load_judge_prompt() -> str:
    try:
        return JUDGE_PROMPT_PATH.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigurationError(f"eval judge prompt unreadable: {JUDGE_PROMPT_PATH}") from exc


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block) for block in content
        )
    return str(content)


def parse_judge_score(text: str) -> float:
    """Deterministic parse of `{"score": 1-5}`; raises ValueError on anything else."""
    match = _JSON_OBJECT_RE.search(text)
    if match is None:
        raise ValueError("no JSON object in judge output")
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise ValueError("judge output is not valid JSON") from exc
    score = payload.get("score") if isinstance(payload, dict) else None
    if isinstance(score, bool) or not isinstance(score, int | float):
        raise ValueError("judge output has no numeric score")
    if not MIN_JUDGE_SCORE <= score <= MAX_JUDGE_SCORE:
        raise ValueError("judge score outside 1-5")
    return float(score)


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


class EvalService:
    def __init__(
        self,
        rag: RagServiceProtocol,
        models: ModelProvider,
        flags: FeatureFlags,
        settings: Settings,
    ) -> None:
        self._rag = rag
        self._models = models
        self._flags = flags
        self._settings = settings

    async def run(self, identity: Identity, request: EvalRunRequest) -> EvalRunResponse:
        if len(request.samples) > self._settings.eval_max_samples:
            raise LimitExceededError(
                f"at most {self._settings.eval_max_samples} samples per run",
                details={"limit": self._settings.eval_max_samples, "got": len(request.samples)},
            )
        judge_alias, judge_model = await self._prepare_judge(request)

        results: list[EvalSampleResult] = []
        for sample in request.samples:  # sequential on purpose: bounded load, stable order
            if request.mode == "retrieval_only":
                results.append(await self._retrieval_only(identity, sample, request.top_k))
            else:
                results.append(await self._full(identity, sample, judge_model))

        recalls = [r.recall for r in results if r.recall is not None]
        judge_scores = [r.judge_score for r in results if r.judge_score is not None]
        return EvalRunResponse(
            run_id=uuid4().hex,
            mode=request.mode,
            sample_count=len(results),
            mean_precision=sum(r.precision for r in results) / len(results),
            mean_recall=_mean(recalls),
            mean_judge_score=_mean(judge_scores),
            judge_alias=judge_alias,
            results=results,
        )

    async def _prepare_judge(
        self, request: EvalRunRequest
    ) -> tuple[str | None, BaseChatModel | None]:
        """Resolve the judge BEFORE any sample runs, so a bad alias costs nothing."""
        if not request.use_llm_judge:
            return None, None
        if request.mode == "retrieval_only":
            raise InvalidRequestError("retrieval_only mode has no answer to judge")
        if not await self._flags.is_enabled(FlagName.LLM_JUDGE):
            raise InvalidRequestError("the llm_judge feature flag is disabled")
        alias = request.judge_alias or self._settings.eval_judge_alias
        if not alias:
            raise InvalidRequestError(
                "use_llm_judge needs judge_alias in the request or EVAL_JUDGE_ALIAS in settings"
            )
        if alias not in self._settings.allowed_chat_aliases:
            raise UnknownModelAliasError("unknown chat alias", details={"alias": alias})
        return alias, self._models.chat(alias, temperature=0.0)

    async def _retrieval_only(
        self, identity: Identity, sample: EvalSample, top_k: int | None
    ) -> EvalSampleResult:
        chunks = await self._rag.retrieve_only(identity, sample.question, top_k=top_k)
        doc_ids = list(dict.fromkeys(chunk["doc_id"] for chunk in chunks))
        precision, recall = retrieval_precision_recall(doc_ids, sample.relevant_doc_ids)
        return EvalSampleResult(
            question=sample.question,
            thread_id=None,
            status="retrieved",
            retrieved_doc_ids=doc_ids,
            precision=precision,
            recall=recall,
        )

    async def _full(
        self, identity: Identity, sample: EvalSample, judge_model: BaseChatModel | None
    ) -> EvalSampleResult:
        thread_id = f"eval-{uuid4().hex}"
        response = await self._rag.query(
            identity,
            QueryRequest(question=sample.question, thread_id=thread_id),
            origin="eval",
            force_hitl_disabled=True,
        )
        precision, recall = retrieval_precision_recall(
            response.retrieved_doc_ids, sample.relevant_doc_ids
        )
        judge_score: float | None = None
        judge_error: str | None = None
        if judge_model is not None:
            judge_score, judge_error = await self._judge(judge_model, sample, response.answer)
        return EvalSampleResult(
            question=sample.question,
            thread_id=thread_id,
            status=response.status.value,
            retrieved_doc_ids=response.retrieved_doc_ids,
            precision=precision,
            recall=recall,
            answer=response.answer,
            citations_verified=response.citations_verified,
            judge_score=judge_score,
            judge_error=judge_error,
        )

    async def _judge(
        self, model: BaseChatModel, sample: EvalSample, answer: str | None
    ) -> tuple[float | None, str | None]:
        if answer is None:
            return None, "no answer to judge"
        parts = [f"<question>{redact_pii(sample.question).text}</question>"]
        if sample.reference_answer:
            parts.append(
                f"<reference_answer>{redact_pii(sample.reference_answer).text}</reference_answer>"
            )
        parts.append(f"<answer>{redact_pii(answer).text}</answer>")
        system_prompt = (
            load_judge_prompt()
        )  # a missing prompt is a deployment fault, not a sample fault
        try:
            reply = await model.ainvoke(
                [SystemMessage(content=system_prompt), HumanMessage(content="\n".join(parts))]
            )
            return parse_judge_score(_message_text(reply.content)), None
        except ValueError as exc:
            return None, f"unparseable judge output: {exc}"
        except Exception as exc:  # a judge failure must not discard the sample's other metrics
            logger.warning("eval judge call failed: %s", type(exc).__name__)
            return None, f"judge call failed: {type(exc).__name__}"
