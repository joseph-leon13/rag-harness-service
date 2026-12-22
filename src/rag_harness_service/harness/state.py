"""Graph state. THREAD fields persist across turns; PER-TURN fields are reset by new_turn_input()
on every turn and have NO reducers (overwrite). Adding a field without classifying it fails
tests/harness/test_harness_state_fields.py."""

import copy
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Annotated, Any, Final, Literal, NotRequired, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from rag_harness_service.models.domain import RetrievedChunk, TurnStatus

INSUFFICIENT_CONTEXT_ANSWER: Final = "Insufficient context in indexed documents."


class ApprovalCandidate(TypedDict):
    doc_id: str
    chunk_id: str
    score: float
    snippet: str  # <= 200 chars, redacted


class ApprovalPayload(TypedDict):
    kind: Literal["low_confidence_review"]
    question: str
    confidence: float
    threshold: float
    candidates: list[ApprovalCandidate]


def union_doc_ids(current: list[str] | None, update: Iterable[str] | None) -> list[str]:
    """Reducer of `source_doc_ids`: unique, first seen first, JSON-serialisable."""
    return list(dict.fromkeys([*(current or []), *(update or [])]))


class HarnessState(TypedDict):
    # ---- thread-scoped ----
    messages: Annotated[list[AnyMessage], add_messages]  # only complete human/AI pairs
    summary: NotRequired[str]  # rolling compaction summary
    # Every document behind an answer in `messages` (and so behind `summary`). Written by the
    # synthesize node in the same update as the messages, so an answer is never stored without its
    # sources. NotRequired: absent from checkpoints written before it, so readers use .get.
    source_doc_ids: NotRequired[Annotated[list[str], union_doc_ids]]
    # ---- per-turn ----
    turn_id: str  # == trace_id
    question: str  # redacted
    effective_question: str  # after HITL edit (redacted)
    skill: str | None
    skill_version: str | None
    model_alias: str
    prompt_version: str
    retrieved: list[RetrievedChunk]
    confidence: float
    retrieval_attempts: int
    needs_review: bool
    hitl_reviewed: bool
    status: str  # TurnStatus value
    answer: str | None
    cited_doc_ids: list[str]
    unknown_citations: list[str]
    citations_verified: bool
    execution_modes: list[str]
    # RetrievalDiagnostics.to_public(); no text. NotRequired: a checkpoint written before this key
    # existed lacks it, so every reader uses .get.
    retrieval_diagnostics: NotRequired[dict[str, Any]]


THREAD_SCOPED_FIELDS: Final = frozenset({"messages", "summary", "source_doc_ids"})
PER_TURN_DEFAULTS: Final[Mapping[str, Any]] = MappingProxyType(
    {
        "turn_id": "",
        "question": "",
        "effective_question": "",
        "skill": None,
        "skill_version": None,
        "model_alias": "",
        "prompt_version": "",
        "retrieved": [],
        "confidence": 0.0,
        "retrieval_attempts": 0,
        "needs_review": False,
        "hitl_reviewed": False,
        "status": TurnStatus.RUNNING.value,
        "answer": None,
        "cited_doc_ids": [],
        "unknown_citations": [],
        "citations_verified": False,
        "execution_modes": [],
        "retrieval_diagnostics": {},
    }
)


def new_turn_input(
    *,
    turn_id: str,
    question: str,
    model_alias: str,
    skill: str | None = None,
    execution_modes: Iterable[str] = (),
) -> dict[str, Any]:
    """The ONLY way a turn starts (query and rewind-fork). Never includes thread fields."""
    state = copy.deepcopy(dict(PER_TURN_DEFAULTS))
    state.update(
        turn_id=turn_id,
        question=question,
        effective_question=question,
        model_alias=model_alias,
        skill=skill,
        execution_modes=list(execution_modes),
    )
    return state
