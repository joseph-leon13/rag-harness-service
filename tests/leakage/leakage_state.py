"""Twin-world observations of stored state: threads, feedback, the review queue and eval runs.

Extends leakage_harness with paths that read what earlier requests left behind. For these, the
hidden world holds the hidden documents AND the state other people derived from them (a privileged
user's answered thread and correction); none of it may change anything the caller observes.

Server-generated ids (trace and turn ids included) are ALIASED, not dropped: each distinct value
becomes `<kind-n>` in order of appearance, so two observations still differ when the links between
objects differ (a checkpoint with another parent, a candidate on another trace). Only durations are
removed.
"""

from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

from langgraph.runtime import Runtime

from rag_harness_service.authz.engine import PolicyEngine
from rag_harness_service.core.exceptions import ServiceError
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.harness import graph as harness_graph
from rag_harness_service.harness.context import HarnessContext
from rag_harness_service.harness.state import HarnessState
from rag_harness_service.repositories.memory import (
    InMemoryEvalDatasetRepository,
    InMemoryFeedbackRepository,
)
from rag_harness_service.schemas.evals import EvalRunRequest, EvalSample
from rag_harness_service.schemas.feedback import FeedbackRequest
from rag_harness_service.schemas.rag import QueryRequest, ResumeRequest, RewindRequest
from rag_harness_service.services.eval import EvalService
from rag_harness_service.services.feedback import CandidateReviewService, FeedbackService
from rag_harness_service.services.provenance import ContinuationGrant, SourceAuthority
from tests.authzhelpers import default_engine
from tests.harness.conftest import Stack
from tests.leakage.leakage_harness import (
    ALL_ATTRIBUTES,
    CLASSIFICATION_AND_ATTRIBUTES,
    DIMENSIONS,
    Dimension,
    Doc,
    Mutant,
    Scenario,
    World,
    build_world,
    differences,
    message_log,
    scrub,
)

# Every key here holds a value the server invents per run (uuid4) or reads off the clock. Nothing
# about the documents can be encoded in them, so their VALUE is meaningless and their identity
# (which object points at which) is what is compared.
DURATION_KEYS = frozenset({"total_ms", "duration_ms"})
ALIASED_KEYS = {
    "trace_id": "trace",  # uuid per turn
    "turn_id": "trace",
    "checkpoint_id": "checkpoint",  # uuid per graph step
    "parent_checkpoint_id": "checkpoint",
    "feedback_id": "feedback",  # uuid4 per submission
    "source_feedback_id": "feedback",
    "example_id": "example",  # uuid4 per approval
    "eval_example_id": "example",
    "run_id": "run",  # uuid4 per eval run
}
CLOCK_KEYS = frozenset({"created_at", "reviewed_at"})

UNKNOWN_ID = "0" * 32  # well-formed, never issued


def canonical(value: Any) -> Any:
    """Plain structure without durations, with generated ids aliased and clock reads masked."""
    aliases: dict[tuple[str, str], str] = {}

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(item) for item in node]
        if not isinstance(node, dict):
            return node
        out: dict[str, Any] = {}
        for key, item in node.items():
            if key in CLOCK_KEYS and item is not None:
                out[key] = "<time>"
            elif key in ALIASED_KEYS and item is not None:
                kind = ALIASED_KEYS[key]
                count = sum(1 for k, _ in aliases if k == kind)
                # renamed: `differences` drops the trace_id and turn_id keys themselves
                out[f"{key}_alias"] = aliases.setdefault((kind, item), f"<{kind}-{count}>")
            else:
                out[key] = walk(item)
        return out

    return walk(scrub(value, DURATION_KEYS))


async def outcome(call: Awaitable[Any]) -> dict[str, Any]:
    """The response or the public error of one service call."""
    try:
        return {"ok": await call}
    except ServiceError as error:
        return {"error": [error.code, error.message, error.details]}


async def collect_stream(stack: Stack, caller: Identity, request: QueryRequest) -> list[Any]:
    events = await stack.service.open_stream(caller, request)
    return [event async for event in events]


# ------------------------------------------------------------------------------ conversations

THREAD = "conv"
# shares no token with any corpus, so the turn stops at approval (the resume path)
UNRELATED_QUESTION = "astronomy telescope nebula parallax"


def _awaiting_approval(result: Any) -> bool:
    if isinstance(result, list):
        return any(type(event).__name__ == "InterruptEvent" for event in result)
    return getattr(result, "interrupt", None) is not None


async def observe_conversation(world: World) -> dict[str, Any]:
    """A multi-turn thread: queries, a stream, approvals (one with an edited question, one
    declined), the checkpoint listing, a rewind replay and a rewind fork. Every step records its
    response and the chat-model messages it caused."""
    stack, caller = world.stack, world.caller
    service = stack.service
    first, second = world.scenario.questions[0], world.scenario.questions[-1]
    observed: dict[str, Any] = {}

    async def step(label: str, call: Awaitable[Any]) -> Any:
        before = len(stack.synth.calls)
        result = await outcome(call)
        observed[label] = {**result, "model_calls": message_log(stack.synth.calls[before:])}
        return result.get("ok")

    async def turn(label: str, call: Awaitable[Any]) -> None:
        if _awaiting_approval(await step(label, call)):
            await step(
                f"{label}_approved",
                service.resume(caller, THREAD, ResumeRequest(approved=True)),
            )

    def ask(question: str) -> QueryRequest:
        return QueryRequest(question=question, thread_id=THREAD)

    await turn("first", service.query(caller, ask(first)))
    await turn("second", service.query(caller, ask(second)))
    await turn("low", service.query(caller, ask(UNRELATED_QUESTION)))
    await turn("stream", collect_stream(stack, caller, ask(first)))
    # an edited question retrieves again, after approval
    await step("edited", service.query(caller, ask(UNRELATED_QUESTION)))
    edit = ResumeRequest(approved=True, edited_question=first)
    await step("edited_approved", service.resume(caller, THREAD, edit))
    await step("declined", service.query(caller, ask(UNRELATED_QUESTION)))
    await step("declined_resume", service.resume(caller, THREAD, ResumeRequest(approved=False)))

    listing = await step("listing", service.list_checkpoints(caller, THREAD))
    before_synthesis = [c for c in listing.checkpoints if c.next_nodes == ["synthesize"]]
    newest, oldest = before_synthesis[0], before_synthesis[-1]  # the listing is newest first

    replay = RewindRequest(checkpoint_id=newest.checkpoint_id)
    await turn("replay", service.rewind(caller, THREAD, replay))
    fork = RewindRequest(checkpoint_id=oldest.checkpoint_id, question=second)
    await turn("fork", service.rewind(caller, THREAD, fork))
    await step("listing_after", service.list_checkpoints(caller, THREAD))
    observed["fast_model_calls"] = message_log(stack.fast.calls)
    return canonical(observed)


# ------------------------------------------------------------------------------ stale threads

MOVED = Doc("v-moved", "zeta eta theta iota")
STALE_SCENARIO = Scenario(
    name="source_moves_out_of_reach",
    visible=(Doc("v-keep", "alpha beta gamma delta"), MOVED),
    hidden=(),
    questions=(),
)
CITING_QUESTION = MOVED.text
LOW_CITING_QUESTION = "zeta kappa lambda mu"  # cosine 0.25 against MOVED: stops at approval
STALE_VERBS = ("query", "stream", "resume", "replay", "fork")


async def _continue_stale_thread(
    stack_factory: Callable[..., Stack], dimension: Dimension, verb: str, *, moved: bool
) -> dict[str, Any]:
    """A thread cites MOVED; MOVED is then deleted and, when `moved`, stored again where the
    caller cannot read it. Then one continuation verb runs."""
    world = await build_world(
        stack_factory, dimension, STALE_SCENARIO, hidden_present=False, lexical=True, hitl=True
    )
    stack, caller, service = world.stack, world.caller, world.stack.service
    question = LOW_CITING_QUESTION if verb == "resume" else CITING_QUESTION
    first = await service.query(caller, QueryRequest(question=question, thread_id=THREAD))
    assert MOVED.doc_id in first.retrieved_doc_ids  # positive control: the thread depends on it
    assert _awaiting_approval(first) is (verb == "resume")
    checkpoint = ""
    if verb in ("replay", "fork"):
        listing = await service.list_checkpoints(caller, THREAD)
        checkpoint = next(
            c.checkpoint_id for c in listing.checkpoints if c.next_nodes == ["synthesize"]
        )

    assert await stack.vectors.delete_document(caller.tenant_id, MOVED.doc_id)
    if moved:
        await world.ingest(MOVED, dimension.hidden[0])

    follow_up = QueryRequest(question="alpha beta gamma delta", thread_id=THREAD)
    calls: dict[str, Callable[[], Awaitable[Any]]] = {
        "query": lambda: service.query(caller, follow_up),
        "stream": lambda: collect_stream(stack, caller, follow_up),
        "resume": lambda: service.resume(caller, THREAD, ResumeRequest(approved=True)),
        "replay": lambda: service.rewind(caller, THREAD, RewindRequest(checkpoint_id=checkpoint)),
        "fork": lambda: service.rewind(
            caller,
            THREAD,
            RewindRequest(checkpoint_id=checkpoint, question=follow_up.question),
        ),
    }
    before = len(stack.synth.calls)
    result = await outcome(calls[verb]())
    return canonical(
        {
            **result,
            "model_calls": message_log(stack.synth.calls[before:]),
            "listing": await service.list_checkpoints(caller, THREAD),
        }
    )


async def stale_thread_problems(
    stack_factory: Callable[..., Stack], dimension: Dimension
) -> list[str]:
    """[] when a source that moved out of reach is indistinguishable from a deleted one AND every
    continuation is refused."""
    problems: list[str] = []
    for verb in STALE_VERBS:
        deleted = await _continue_stale_thread(stack_factory, dimension, verb, moved=False)
        hidden = await _continue_stale_thread(stack_factory, dimension, verb, moved=True)
        problems += [f"{verb}: {line}" for line in differences(deleted, hidden)]
        if hidden.get("error", [None])[0] != "THREAD_STALE" or hidden["model_calls"]:
            problems.append(f"{verb}: the stale thread was continued")
    return problems


# -------------------------------------------------------------------------- compaction

COMPACTION = {"compaction_trigger_pairs": 2, "compaction_keep_pairs": 1}
SUMMARY_PREFIX = "SUMMARY OF:"


def summarize_what_it_is_given(messages: list[Any]) -> str:
    """A fast-model script whose summary depends on everything it was asked to summarise."""
    return f"{SUMMARY_PREFIX} {messages[-1].content}"


async def observe_compaction(world: World) -> dict[str, Any]:
    """Enough turns for history compaction to run and its summary to reach a later prompt."""
    stack, caller = world.stack, world.caller
    questions = world.scenario.questions
    observed: dict[str, Any] = {}
    for index in range(4):
        request = QueryRequest(question=questions[index % len(questions)], thread_id=THREAD)
        observed[f"turn_{index}"] = await stack.service.query(caller, request)
    observed["model_calls"] = message_log(stack.synth.calls)
    observed["fast_model_calls"] = message_log(stack.fast.calls)
    return canonical(observed)


# --------------------------------------------------------------- feedback, review, eval runs


def privileged_reader(dimension: Dimension) -> Identity:
    """Someone who may read every document hidden along `dimension` and review feedback."""
    return Identity(
        tenant_id=dimension.hidden[0].tenant_id,
        user_id="privileged",
        clearance=Classification.RESTRICTED,
        roles=frozenset({"admin"}),
        **ALL_ATTRIBUTES,
    )


async def observe_review(world: World) -> tuple[dict[str, Any], dict[str, Any]]:
    """(what the caller and a same-authority reviewer see, facts about the privileged activity).

    Facts are for positive controls only and are never compared between worlds."""
    stack, caller = world.stack, world.caller
    engine = default_engine()
    examples = InMemoryEvalDatasetRepository()
    feedback = InMemoryFeedbackRepository(examples)
    submissions = FeedbackService(stack.traces, feedback)
    review = CandidateReviewService(
        policy=engine,
        authority=SourceAuthority(stack.vectors, engine),
        traces=stack.traces,
        feedback=feedback,
    )
    evals = EvalService(stack.service, stack.provider, stack.flags, stack.settings)
    reviewer = replace(caller, user_id="reviewer", roles=frozenset({"admin"}))
    first, second = world.scenario.questions[0], world.scenario.questions[-1]

    def correction(trace_id: str, answer: str) -> FeedbackRequest:
        return FeedbackRequest(trace_id=trace_id, rating="down", corrected_answer=answer)

    facts: dict[str, Any] = {}
    hidden_trace, hidden_candidate = UNKNOWN_ID, UNKNOWN_ID
    if world.hidden_present:
        privileged = privileged_reader(world.dimension)
        answered = await stack.service.query(
            privileged, QueryRequest(question=first, thread_id="privileged-thread")
        )
        submitted = await submissions.submit(
            privileged, correction(answered.trace_id, "privileged correction")
        )
        hidden_trace, hidden_candidate = answered.trace_id, submitted.feedback_id
        facts["retrieved"] = answered.retrieved_doc_ids
        facts["listed_for_privileged"] = [
            c.feedback_id for c in await review.list_pending(privileged)
        ]
        facts["candidate"] = hidden_candidate

    prompts_before = len(stack.synth.calls)
    observed: dict[str, Any] = {}
    ids: list[str] = []
    for index, question in enumerate((first, second)):
        response = await stack.service.query(
            caller, QueryRequest(question=question, thread_id="reviewed")
        )
        submitted = await submissions.submit(
            caller, correction(response.trace_id, f"correction {index}")
        )
        ids.append(submitted.feedback_id)
        observed[f"turn_{index}"] = {"query": response, "feedback": submitted}

    async def decide(feedback_id: str, approve: bool) -> dict[str, Any]:
        record, example_id = await review.review(reviewer, feedback_id, approve=approve)
        # named, so the generated example id is aliased rather than compared as a bare string
        return {"record": record, "eval_example_id": example_id}

    observed["feedback_on_another_callers_trace"] = await outcome(
        submissions.submit(caller, correction(hidden_trace, "probe"))
    )
    observed["candidates"] = await review.list_pending(reviewer)
    observed["candidates_limited"] = await review.list_pending(reviewer, limit=1)
    observed["review_of_hidden_candidate"] = await outcome(decide(hidden_candidate, True))
    observed["approve"] = await outcome(decide(ids[0], True))
    observed["reject"] = await outcome(decide(ids[1], False))
    observed["candidates_after"] = await review.list_pending(reviewer)
    observed["eval_examples"] = await examples.list_for_tenant(caller.tenant_id)
    scenario = world.scenario
    documents = (*scenario.visible, *scenario.visible_raw, *scenario.hidden, *scenario.hidden_raw)
    observed["eval_run"] = await evals.run(
        reviewer,
        EvalRunRequest(
            mode="retrieval_only",
            samples=[
                EvalSample(question=q, relevant_doc_ids=[d.doc_id for d in documents])
                for q in scenario.questions
            ],
        ),
    )
    observed["model_calls"] = message_log(stack.synth.calls[prompts_before:])
    return canonical(observed), facts


# ----------------------------------------------------------------------------------- mutants


@contextmanager
def continuation_gate_removed(patcher: Any) -> Iterator[None]:
    """Mutant: a continuation grant is minted without checking the thread's sources."""

    async def unchecked(self, identity, thread_id, doc_ids):
        return ContinuationGrant(identity.tenant_id, identity.user_id, thread_id)

    patcher.setattr(SourceAuthority, "authorize_continuation", unchecked)
    yield


@contextmanager
def review_visibility_check_removed(patcher: Any) -> Iterator[None]:
    """Mutant: the review queue shows every candidate whose trace still exists."""

    async def unchecked(self, reviewer, trace):
        return trace

    patcher.setattr(CandidateReviewService, "_readable_trace", unchecked)
    yield


@contextmanager
def every_scope_widened(patcher: Any) -> Iterator[None]:
    """Mutant: the policy engine gives every caller the top clearance and every attribute."""
    original = PolicyEngine.scope_for

    def widened(self, identity):
        return original(
            self, replace(identity, clearance=Classification.RESTRICTED, **ALL_ATTRIBUTES)
        )

    patcher.setattr(PolicyEngine, "scope_for", widened)
    yield


@contextmanager
def re_retrieval_widens_scope(patcher: Any) -> Iterator[None]:
    """Mutant: the retrieval that follows an edited question runs with every clearance and
    attribute; the first retrieval of a turn is untouched. Install before the graph is built."""
    make_node = harness_graph.make_retrieve_node

    def make_leaky_node(deps):
        retrieve = make_node(deps)

        async def leaky(state: HarnessState, runtime: Runtime[HarnessContext]):
            if state["retrieval_attempts"]:
                identity = replace(
                    runtime.context.identity,
                    clearance=Classification.RESTRICTED,
                    **ALL_ATTRIBUTES,
                )
                context = replace(runtime.context, identity=identity)
                runtime = replace(runtime, context=context)
            return await retrieve(state, runtime)

        return leaky

    patcher.setattr(harness_graph, "make_retrieve_node", make_leaky_node)
    yield


STATE_MUTANTS: dict[str, Mutant] = {
    "re-retrieval widens scope": Mutant(re_retrieval_widens_scope, CLASSIFICATION_AND_ATTRIBUTES),
    "continuation gate removed": Mutant(continuation_gate_removed, tuple(DIMENSIONS)),
    # another tenant's traces are never listed: the repository keys them by tenant
    "review visibility check removed": Mutant(
        review_visibility_check_removed, CLASSIFICATION_AND_ATTRIBUTES
    ),
    "every scope widened": Mutant(every_scope_widened, CLASSIFICATION_AND_ATTRIBUTES),
}


def state_cases(*names: str) -> list[tuple[str, str]]:
    return [(name, dimension) for name in names for dimension in STATE_MUTANTS[name].dimensions]
