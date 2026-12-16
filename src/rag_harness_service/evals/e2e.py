"""Answer (e2e) mode: ask the REAL answer path each question and classify what it says.

The answer path is `services.rag.RagService` over the run's own repositories, model provider and
harness deps (the pieces the retrieval runner already uses); nothing is re-implemented here and
nothing from FastAPI or `container.py` is imported. What differs from the API is only what the
in-API eval (`services/eval.py`) also forces: a memory checkpointer, human review off, `origin=
"eval"` and a fresh thread for every attempt, so no attempt sees another's history.

Each attempt is classified by `evals.metrics.checks.classify_answer` and recorded as an
`E2EAttempt`, which also keeps the redacted question and the redacted passages the model was
given, in prompt order. Those are read back from the thread's checkpoint (the graph state the
service itself built the prompt from), not rebuilt. A run file with attempts therefore holds
question and passage text; see `evals.schemas.E2EAttempt`.

A failed attempt aborts the run: a missing answer is not a wrong answer, and a rate computed over
fewer attempts than asked would pass for a clean one.
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, get_args
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph

from rag_harness_service.core.flags import FeatureFlags, default_flag_values
from rag_harness_service.core.security.identity import Identity
from rag_harness_service.domain_profile.schema import CheckFamily, CheckSpec
from rag_harness_service.evals.datasets.model import EvalQuery
from rag_harness_service.evals.metrics.checks import classify_answer
from rag_harness_service.evals.metrics.ranking import all_n_correct_rate
from rag_harness_service.evals.schemas import E2EAttempt, ItemResult, Outcome
from rag_harness_service.harness.context import HarnessDeps, thread_config
from rag_harness_service.harness.graph import build_graph
from rag_harness_service.models.domain import TurnStatus
from rag_harness_service.repositories.factory import Repositories
from rag_harness_service.schemas.rag import QueryRequest
from rag_harness_service.services.rag import RagService

# Every family is on: the profile loader that would pick them per dataset is not built yet, and a
# dataset's expectations name their own family.
E2E_CHECKS: Final = CheckSpec(families=list(get_args(CheckFamily)))
OUTCOMES: Final[tuple[Outcome, ...]] = ("correct", "wrong", "couldnt_confirm", "honest_refusal")
PASSING: Final = frozenset({"correct", "honest_refusal"})  # what the dataset's expectation asked


class AnswerRunError(RuntimeError):
    """An attempt could not be completed or judged; the message names the query."""


@dataclass(frozen=True, slots=True)
class AnswerPath:
    service: RagService
    graph: CompiledStateGraph
    chat_alias: str
    repeats: int


def build_answer_path(
    *, deps: HarnessDeps, repos: Repositories, chat_alias: str, repeats: int
) -> AnswerPath:
    graph = build_graph(deps, InMemorySaver())
    service = RagService(
        graph=graph,
        deps=deps,
        traces=repos.traces,
        episodic=repos.episodic,
        flags=FeatureFlags(repos.flag_store, default_flag_values(deps.settings)),
    )
    return AnswerPath(service=service, graph=graph, chat_alias=chat_alias, repeats=repeats)


def reference_text(query: EvalQuery) -> str | None:
    """The FIRST expected value, as the one canonical reference answer. The values are any-of
    alternatives, so joining them would make a judge treat all of them as required. None for a
    refusal (its values are what must NOT appear, so they are no reference answer)."""
    expected = query.expected
    if expected is None or expected.kind == "refusal":
        return None
    return expected.values[0] if expected.values else None


async def answer_attempts(
    path: AnswerPath, identity: Identity, query: EvalQuery
) -> list[E2EAttempt]:
    """`path.repeats` attempts at one question, each on a fresh thread."""
    expected = query.expected
    if expected is None:
        raise AnswerRunError(f"query {query.query_id!r} has no expected answer")
    attempts: list[E2EAttempt] = []
    for _ in range(path.repeats):
        thread_id = f"eval-{uuid4().hex}"
        started = time.perf_counter()
        response = await path.service.query(
            identity,
            QueryRequest(question=query.text, thread_id=thread_id, model_alias=path.chat_alias),
            origin="eval",
            force_hitl_disabled=True,
        )
        latency_ms = (time.perf_counter() - started) * 1000
        if response.status is not TurnStatus.ANSWERED or response.answer is None:
            raise AnswerRunError(
                f"query {query.query_id!r} ended {response.status.value} without an answer"
            )
        snapshot = await path.graph.aget_state(thread_config(identity, thread_id))
        state = snapshot.values
        try:
            outcome, leak = classify_answer(expected, response.answer, checks=E2E_CHECKS)
        except ValueError as error:
            raise AnswerRunError(f"query {query.query_id!r}: {error}") from None
        attempts.append(
            E2EAttempt(
                outcome=outcome,
                leak=leak,
                answer=response.answer,
                latency_ms=latency_ms,
                question=state["effective_question"],
                contexts=[chunk["text"] for chunk in state["retrieved"]],
                reference=reference_text(query),
            )
        )
    return attempts


def e2e_leak_count(items: Sequence[ItemResult]) -> int:
    """Attempts whose answer revealed a hidden value. It is added to the `hidden_leaks` counter,
    which is a hard-zero counter of the decision rules."""
    return sum(attempt.leak for item in items for attempt in item.e2e or ())


def summarize_e2e(items: Sequence[ItemResult]) -> dict[str, float] | None:
    """Per-outcome attempt counts, the all-N-correct rate (queries answered as expected on EVERY
    attempt, none of them a leak) and the leak count; None when no item carries attempts."""
    answered = [item for item in items if item.e2e]
    if not answered:
        return None
    attempts = [attempt for item in answered for attempt in item.e2e or ()]
    summary: dict[str, float] = {"queries": float(len(answered)), "attempts": float(len(attempts))}
    summary.update({name: float(sum(a.outcome == name for a in attempts)) for name in OUTCOMES})
    summary["all_n_correct_rate"] = all_n_correct_rate(
        {
            item.query_id: [a.outcome in PASSING and not a.leak for a in item.e2e or ()]
            for item in answered
        }
    )
    summary["leak_count"] = float(e2e_leak_count(items))
    return summary
