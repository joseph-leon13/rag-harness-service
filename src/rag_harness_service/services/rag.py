"""RagService: the only caller of the compiled graph.

Chokepoints in this file:
- `_context`: builds the per-invocation HarnessContext (HITL gate = killswitch AND flag AND NOT
  forced off). Context is never checkpointed, so `_run` / `_astream` pass it on EVERY graph call
  (query, resume, rewind replay and fork, streaming).
- `_complete_turn`: the single place that derives the response status, saves the trace (ANSWERED
  turns only, idempotent by trace_id) and records the episode.
- `_lock_for`: one asyncio lock per internal (tenant-and-user-prefixed) thread id.
Graph configs come only from `thread_config()`; this module never spells out their keys.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
import weakref
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Final, Literal

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from rag_harness_service.core.exceptions import (
    ConflictError,
    ServiceError,
    ThreadAwaitingApprovalError,
    ThreadNotAwaitingApprovalError,
    UnknownModelAliasError,
    unavailable,
)
from rag_harness_service.core.flags import FlagName
from rag_harness_service.core.observability import (
    log_span,
    new_trace_id,
    telemetry_span,
    trace_scope,
)
from rag_harness_service.core.safety import redact_pii
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.harness.context import (
    APPROVAL_NODE,
    COMPACT_NODE,
    SYNTHESIZE_NODE,
    HarnessContext,
    HarnessDeps,
    checkpoint_id_of,
    internal_thread_id,
    thread_config,
)
from rag_harness_service.harness.prompting import message_text
from rag_harness_service.harness.retrieval import retrieve_chunks
from rag_harness_service.harness.state import new_turn_input
from rag_harness_service.models.domain import (
    Episode,
    ExecutionMode,
    RetrievedChunk,
    TraceRecord,
    TurnStatus,
)
from rag_harness_service.repositories.base import EpisodicMemoryRepository, TraceRepository
from rag_harness_service.retrieval.config import (
    RETRIEVAL_FLAGS,
    RetrievalConfig,
    resolve_retrieval_config,
)
from rag_harness_service.schemas.rag import (
    CheckpointListResponse,
    CheckpointSummary,
    QueryRequest,
    QueryResponse,
    ResumeRequest,
    RetrievalDiagnosticsOut,
    RewindRequest,
)
from rag_harness_service.services.contracts import (
    ErrorEvent,
    FinalEvent,
    InterruptEvent,
    StreamEvent,
    TokenEvent,
)
from rag_harness_service.services.provenance import ContinuationGrant, SourceAuthority

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

    from rag_harness_service.core.flags import FeatureFlags

logger = logging.getLogger(__name__)

MAX_LISTED_CHECKPOINTS: Final = 100
STREAM_MODES: Final = ["updates", "messages"]
INTERRUPT_KEY: Final = "__interrupt__"
MAX_MODEL_ID_LENGTH: Final = 128


@dataclass(frozen=True, slots=True)
class PreparedTurn:
    thread_id: str
    config: RunnableConfig
    graph_input: dict[str, Any]
    model_alias: str


def unique_in_order(items: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(items))


def clean_model_id(raw: str) -> str | None:
    """The Gateway's model name as stored on a trace: printable characters only (no control
    character, NUL or lone surrogate, which Postgres or a log line could not take) and at most
    MAX_MODEL_ID_LENGTH long. None when nothing is left."""
    text = "".join(char for char in raw if char.isprintable()).strip()
    return text[:MAX_MODEL_ID_LENGTH] or None


def answer_model_name(messages: Sequence[Any]) -> str | None:
    """The model the Gateway reports for the answer (the last AI message's
    `response_metadata["model_name"]`), or None when it reports nothing usable."""
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            name = message.response_metadata.get("model_name")
            return clean_model_id(name) if isinstance(name, str) else None
    return None


class RagService:
    def __init__(
        self,
        *,
        graph: CompiledStateGraph,
        deps: HarnessDeps,
        traces: TraceRepository,
        episodic: EpisodicMemoryRepository,
        flags: FeatureFlags,
    ) -> None:
        self._graph = graph
        self._deps = deps
        self._traces = traces
        self._episodic = episodic
        self._flags = flags
        self._authority = SourceAuthority(deps.vectors, deps.policy)
        self._locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()

    # ------------------------------------------------------------------ chokepoints

    async def _retrieval_config(self) -> RetrievalConfig:
        """Settings say what is on; the flags (one store read) can only turn a stage off."""
        flags = await self._flags.values(RETRIEVAL_FLAGS)
        return resolve_retrieval_config(self._deps.settings, flags)

    async def _context(self, identity: Identity, force_hitl_disabled: bool) -> HarnessContext:
        settings = self._deps.settings
        hitl = (
            not force_hitl_disabled
            and settings.enable_hitl_low_confidence
            and await self._flags.is_enabled(FlagName.HITL_LOW_CONFIDENCE)
        )
        return HarnessContext(
            identity=identity,
            hitl_enabled=hitl,
            hitl_min_confidence=settings.hitl_min_confidence,
            compaction_enabled=await self._flags.is_enabled(FlagName.HISTORY_COMPACTION),
            top_k=settings.retrieval_top_k,
            retrieval=await self._retrieval_config(),
        )

    async def _run(
        self,
        graph_input: dict[str, Any] | Command | None,
        config: RunnableConfig,
        identity: Identity,
        *,
        grant: ContinuationGrant,
        thread_id: str,
        trace_id: str,
        origin: Literal["api", "eval"] = "api",
        force_hitl_disabled: bool = False,
    ) -> dict[str, Any]:
        self._require_grant(grant, identity, thread_id)
        # `trace_id` is the id the turn's TraceRecord will carry; every model call inside the
        # scope sends it to the Gateway as x-litellm-trace-id. The scope is bound here, in a plain
        # coroutine that owns the whole graph call.
        # Span attributes are ids and enums only: never question, answer or retrieved text.
        with (
            trace_scope(trace_id),
            log_span(
                "rag.turn",
                trace_id=trace_id,
                tenant_id=identity.tenant_id,
                thread_id=thread_id,
                origin=origin,
                outcome="error",
            ) as span,
        ):
            context = await self._context(identity, force_hitl_disabled)
            values = await self._graph.ainvoke(graph_input, config, context=context)
            span["outcome"] = "interrupted" if values.get(INTERRUPT_KEY) else "completed"
            return values

    async def _astream(
        self,
        graph_input: dict[str, Any] | Command | None,
        config: RunnableConfig,
        identity: Identity,
        *,
        grant: ContinuationGrant,
        thread_id: str,
        trace_id: str,
        origin: Literal["api", "eval"] = "api",
        force_hitl_disabled: bool = False,
    ) -> AsyncIterator[tuple[str, Any]]:
        """Streams the graph. The trace scope is bound by a task that owns the WHOLE iteration:
        a ContextVar token can only be reset in the Context that set it, and an async generator
        may be finalized from another one, so the scope never straddles a `yield`. A bounded queue
        keeps the backpressure of a plain `async for`."""
        self._require_grant(grant, identity, thread_id)
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=1)

        async def produce() -> None:
            try:
                with (
                    trace_scope(trace_id),
                    log_span(
                        "rag.turn",
                        trace_id=trace_id,
                        tenant_id=identity.tenant_id,
                        thread_id=thread_id,
                        origin=origin,
                        outcome="error",
                        streaming=True,
                    ) as span,
                ):
                    context = await self._context(identity, force_hitl_disabled)
                    async for item in self._graph.astream(
                        graph_input, config, context=context, stream_mode=STREAM_MODES
                    ):
                        await queue.put(("item", item))
                    span["outcome"] = "completed"
                await queue.put(("done", None))
            except Exception as exc:
                await queue.put(("error", exc))

        producer = asyncio.create_task(produce(), name=f"rag-stream-{trace_id}")
        try:
            while True:
                if queue.empty() and producer.done():
                    # The producer died without a final marker (cancelled, killed): never wait
                    # for an item that cannot come.
                    raise ServiceError("the stream ended unexpectedly")
                getter = asyncio.ensure_future(queue.get())
                try:
                    await asyncio.wait({getter, producer}, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    if not getter.done():
                        getter.cancel()
                if not getter.done() or getter.cancelled():
                    continue
                kind, payload = getter.result()
                if kind == "item":
                    yield payload
                elif kind == "error":
                    raise payload
                else:
                    return
        finally:
            producer.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await producer

    @staticmethod
    def _require_grant(grant: ContinuationGrant, identity: Identity, thread_id: str) -> None:
        if not grant.covers(identity, thread_id):
            raise ServiceError("continuation grant does not belong to this caller and thread")

    async def _authorize_continuation(
        self, identity: Identity, thread_id: str, snapshot: Any
    ) -> ContinuationGrant:
        """THE gate for stored thread state: the thread may continue only if every document it was
        built from is readable by the CURRENT caller. Sources are the documents in the snapshot's
        stored chunks (a resume or replay reuses them), the snapshot's `source_doc_ids` (what the
        answers in its history were built from, checkpointed with them) and the caller's own
        answered turns of this thread (which cover checkpoints written before that field).
        Over-including is the safe direction. A new thread has none, so it takes the same path."""
        values = getattr(snapshot, "values", None) or {}
        from_snapshot = {chunk["doc_id"] for chunk in values.get("retrieved") or []}
        from_snapshot.update(values.get("source_doc_ids") or [])
        from_turns = await self._traces.thread_source_doc_ids(
            identity.tenant_id, identity.user_id, thread_id
        )
        return await self._authority.authorize_continuation(
            identity, thread_id, from_snapshot | from_turns
        )

    async def _fork(
        self,
        checkpoint_config: RunnableConfig,
        turn_input: dict[str, Any],
        grant: ContinuationGrant,
    ) -> RunnableConfig:
        """The only graph write: a new turn on the history as of a checkpoint (needs a grant)."""
        return await self._graph.aupdate_state(checkpoint_config, turn_input, as_node=COMPACT_NODE)

    def _lock_for(self, identity: Identity, thread_id: str) -> asyncio.Lock:
        key = internal_thread_id(identity, thread_id)
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return lock

    async def _complete_turn(
        self,
        identity: Identity,
        thread_id: str,
        values: dict[str, Any],
        interrupts: Sequence[Any] | None,
        origin: Literal["api", "eval"],
    ) -> QueryResponse:
        retrieved: list[RetrievedChunk] = values.get("retrieved", [])
        doc_ids = unique_in_order([chunk["doc_id"] for chunk in retrieved])
        modes = list(values.get("execution_modes", []))
        confidence = values.get("confidence")
        diagnostics: dict[str, Any] = (
            values.get("retrieval_diagnostics") or {}
        )  # absent on old state
        retrieval = RetrievalDiagnosticsOut.model_validate(diagnostics) if diagnostics else None

        if interrupts:
            return QueryResponse(
                thread_id=thread_id,
                trace_id=None,
                status=TurnStatus.AWAITING_APPROVAL,
                answer=None,
                retrieved_doc_ids=doc_ids,
                confidence=confidence,
                execution_modes=modes,
                interrupt=dict(interrupts[0].value),
                retrieval=retrieval,
            )

        status = TurnStatus(values.get("status", TurnStatus.RUNNING.value))
        if status is TurnStatus.DECLINED:
            return QueryResponse(
                thread_id=thread_id,
                trace_id=None,
                status=status,
                answer=None,
                retrieved_doc_ids=doc_ids,
                confidence=confidence,
                execution_modes=modes,
                retrieval=retrieval,
            )
        if status is not TurnStatus.ANSWERED or values.get("answer") is None:
            raise ServiceError("turn finished without an answer or an interrupt")

        trace_id: str = values["turn_id"]
        now = datetime.now(UTC)
        model_alias: str = values["model_alias"]
        model_id = answer_model_name(values.get("messages", []))
        await self._traces.save(
            TraceRecord(
                trace_id=trace_id,
                tenant_id=identity.tenant_id,
                user_id=identity.user_id,
                thread_id=thread_id,
                question=values["question"],
                effective_question=values["effective_question"],
                retrieved_doc_ids=tuple(doc_ids),
                source_doc_ids=tuple(values.get("source_doc_ids") or ()),
                retrieved_chunk_ids=tuple(chunk["chunk_id"] for chunk in retrieved),
                answer=values["answer"],
                model_alias=model_alias,
                model_id=model_id,
                prompt_version=values["prompt_version"],
                skill_name=values.get("skill"),
                skill_version=values.get("skill_version"),
                execution_modes=tuple(modes),
                citations_verified=values["citations_verified"],
                unknown_citations=tuple(values["unknown_citations"]),
                origin=origin,
                created_at=now,
                max_classification=max(
                    (Classification(chunk["classification"]) for chunk in retrieved),
                    key=lambda classification: classification.rank,
                    default=None,
                ),
                retrieval_config_hash=diagnostics.get("config_hash"),
                retrieval_diagnostics=diagnostics or None,
            )
        )
        await self._episodic.record(
            Episode(
                tenant_id=identity.tenant_id,
                user_id=identity.user_id,
                thread_id=thread_id,
                trace_id=trace_id,
                question=values["effective_question"],
                answer=values["answer"],
                created_at=now,
            )
        )
        return QueryResponse(
            thread_id=thread_id,
            trace_id=trace_id,
            status=status,
            answer=values["answer"],
            citations=list(values["cited_doc_ids"]),
            unknown_citations=list(values["unknown_citations"]),
            citations_verified=values["citations_verified"],
            retrieved_doc_ids=doc_ids,
            confidence=confidence,
            execution_modes=modes,
            retrieval=retrieval,
        )

    # ------------------------------------------------------------------ validation helpers

    def _validate_alias(self, alias: str | None) -> str:
        resolved = alias or self._deps.settings.chat_alias_synthesis
        if resolved not in self._deps.settings.allowed_chat_aliases:
            raise UnknownModelAliasError("unknown chat alias", details={"alias": resolved})
        return resolved

    def _validate_checkpoint_alias(self, values: dict[str, Any] | None) -> None:
        """A resumed or replayed turn takes its model alias from checkpoint state, which was valid
        when it was written but may not be now (settings change): check it again."""
        alias = (values or {}).get("model_alias")
        if not isinstance(alias, str) or alias not in self._deps.settings.allowed_chat_aliases:
            raise UnknownModelAliasError(
                "the thread's model alias is no longer allowed",
                details={"alias": alias if isinstance(alias, str) else None},
            )

    def _prepare_turn(
        self,
        identity: Identity,
        request: QueryRequest,
        *,
        origin: Literal["api", "eval"],
    ) -> PreparedTurn:
        alias = self._validate_alias(request.model_alias)
        if request.skill:
            self._deps.skills.load(request.skill)  # InvalidRequestError / UnknownSkillError
        thread_id = request.thread_id or uuid.uuid4().hex
        config = thread_config(identity, thread_id)  # validates thread_id
        return PreparedTurn(
            thread_id=thread_id,
            config=config,
            graph_input=self._turn_input(
                question=request.question,
                alias=alias,
                skill=request.skill,
                origin=origin,
            ),
            model_alias=alias,
        )

    def _turn_input(
        self, *, question: str, alias: str, skill: str | None, origin: Literal["api", "eval"]
    ) -> dict[str, Any]:
        with telemetry_span("rag.redact") as span:
            redaction = redact_pii(question)
            span["redactions"] = sum(redaction.counts.values())
        modes: list[str] = []
        if redaction.redacted:
            modes.append(ExecutionMode.PII_REDACTED.value)
        if skill:
            modes.append(ExecutionMode.SKILL.value)
        if origin == "eval":
            modes.append(ExecutionMode.EVAL.value)
        return new_turn_input(
            turn_id=new_trace_id(),
            question=redaction.text,
            model_alias=alias,
            skill=skill,
            execution_modes=modes,
        )

    async def _open_thread(self, identity: Identity, turn: PreparedTurn) -> ContinuationGrant:
        """A new turn on a thread: not awaiting approval, and its sources still readable."""
        snapshot = await self._graph.aget_state(turn.config)
        if snapshot.next == (APPROVAL_NODE,):
            raise ThreadAwaitingApprovalError("thread is awaiting approval; resume it first")
        return await self._authorize_continuation(identity, turn.thread_id, snapshot)

    # ------------------------------------------------------------------ protocol

    async def query(
        self,
        identity: Identity,
        request: QueryRequest,
        *,
        origin: Literal["api", "eval"] = "api",
        force_hitl_disabled: bool = False,
    ) -> QueryResponse:
        turn = self._prepare_turn(identity, request, origin=origin)
        async with self._lock_for(identity, turn.thread_id):
            grant = await self._open_thread(identity, turn)
            values = await self._run(
                turn.graph_input,
                turn.config,
                identity,
                grant=grant,
                thread_id=turn.thread_id,
                trace_id=turn.graph_input["turn_id"],
                origin=origin,
                force_hitl_disabled=force_hitl_disabled,
            )
            return await self._complete_turn(
                identity, turn.thread_id, values, values.get(INTERRUPT_KEY), origin
            )

    async def open_stream(
        self, identity: Identity, request: QueryRequest
    ) -> AsyncIterator[StreamEvent]:
        turn = self._prepare_turn(identity, request, origin="api")
        await self._open_thread(identity, turn)  # eager: a real HTTP error before any byte
        return self._stream_events(identity, turn)

    async def _stream_events(
        self, identity: Identity, turn: PreparedTurn
    ) -> AsyncIterator[StreamEvent]:
        async with self._lock_for(identity, turn.thread_id):
            try:
                grant = await self._open_thread(identity, turn)
                interrupts: list[Any] = []
                async for mode, chunk in self._astream(
                    turn.graph_input,
                    turn.config,
                    identity,
                    grant=grant,
                    thread_id=turn.thread_id,
                    trace_id=turn.graph_input["turn_id"],
                ):
                    if mode == "messages":
                        message, metadata = chunk
                        if (
                            metadata.get("langgraph_node") == SYNTHESIZE_NODE
                            and isinstance(message, AIMessage)
                            and (text := message_text(message))
                        ):
                            yield TokenEvent(text=text)
                    elif mode == "updates" and INTERRUPT_KEY in chunk:
                        interrupts.extend(chunk[INTERRUPT_KEY])
                if interrupts:
                    yield InterruptEvent(
                        thread_id=turn.thread_id, payload=dict(interrupts[0].value)
                    )
                    return
                snapshot = await self._graph.aget_state(turn.config)
                response = await self._complete_turn(
                    identity, turn.thread_id, dict(snapshot.values), None, "api"
                )
                yield FinalEvent(response=response)
            except ServiceError as exc:
                yield ErrorEvent(code=exc.code, message=exc.message)
            except Exception:
                logger.exception("streaming turn failed")
                yield ErrorEvent(code="INTERNAL_ERROR", message="internal error")

    async def resume(
        self, identity: Identity, thread_id: str, decision: ResumeRequest
    ) -> QueryResponse:
        config = thread_config(identity, thread_id)
        async with self._lock_for(identity, thread_id):
            snapshot = await self._graph.aget_state(config)
            if snapshot.created_at is None:
                raise unavailable("thread", thread_id)
            if snapshot.next != (APPROVAL_NODE,):
                raise ThreadNotAwaitingApprovalError("thread is not awaiting approval")
            self._validate_checkpoint_alias(snapshot.values)
            grant = await self._authorize_continuation(identity, thread_id, snapshot)
            edited = redact_pii(decision.edited_question).text if decision.edited_question else None
            values = await self._run(
                Command(resume={"approved": decision.approved, "edited_question": edited}),
                config,
                identity,
                grant=grant,
                thread_id=thread_id,
                trace_id=snapshot.values.get("turn_id") or new_trace_id(),
            )
            return await self._complete_turn(
                identity, thread_id, values, values.get(INTERRUPT_KEY), "api"
            )

    async def rewind(
        self, identity: Identity, thread_id: str, request: RewindRequest
    ) -> QueryResponse:
        config = thread_config(identity, thread_id)
        checkpoint_config = thread_config(identity, thread_id, checkpoint_id=request.checkpoint_id)
        alias = self._validate_alias(None)
        async with self._lock_for(identity, thread_id):
            head = await self._graph.aget_state(config)
            if head.created_at is None:
                raise unavailable("thread", thread_id)
            if head.next == (APPROVAL_NODE,):
                raise ThreadAwaitingApprovalError("thread is awaiting approval; resume it first")
            checkpoint = await self._graph.aget_state(checkpoint_config)
            if checkpoint.created_at is None:
                raise unavailable("checkpoint", request.checkpoint_id)
            grant = await self._authorize_continuation(identity, thread_id, checkpoint)

            if request.question is None:  # replay: nodes after the checkpoint re-execute
                if not checkpoint.next:
                    raise ConflictError("checkpoint is terminal; nothing to replay")
                self._validate_checkpoint_alias(checkpoint.values)
                run_config = checkpoint_config
                # A replay yields a NEW answer under its own id (see below): the Gateway calls
                # carry that id too, so the trace joins to them.
                trace_id = new_trace_id()
            else:  # fork: new turn on the history as of the checkpoint, continuing at retrieve
                turn_input = self._turn_input(
                    question=request.question, alias=alias, skill=None, origin="api"
                )
                forked = await self._fork(checkpoint_config, turn_input, grant)
                run_config = thread_config(
                    identity, thread_id, checkpoint_id=checkpoint_id_of(forked)
                )
                trace_id = turn_input["turn_id"]
            values = await self._run(
                None, run_config, identity, grant=grant, thread_id=thread_id, trace_id=trace_id
            )
            if request.question is None:
                # A replay yields a NEW answer under the checkpointed turn id. Traces are
                # first-write-wins by trace_id, so give the replay its own id: feedback must
                # join to the answer the user actually saw.
                values = {**values, "turn_id": trace_id}
            return await self._complete_turn(
                identity, thread_id, values, values.get(INTERRUPT_KEY), "api"
            )

    async def list_checkpoints(self, identity: Identity, thread_id: str) -> CheckpointListResponse:
        config = thread_config(identity, thread_id)
        head = await self._graph.aget_state(config)
        if head.created_at is None:
            raise unavailable("thread", thread_id)
        summaries: list[CheckpointSummary] = []
        async for snapshot in self._graph.aget_state_history(config, limit=MAX_LISTED_CHECKPOINTS):
            values = snapshot.values or {}
            step = (snapshot.metadata or {}).get("step")
            summaries.append(
                CheckpointSummary(
                    checkpoint_id=checkpoint_id_of(snapshot.config) or "",
                    parent_checkpoint_id=checkpoint_id_of(snapshot.parent_config),
                    created_at=snapshot.created_at,
                    step=step if isinstance(step, int) else None,
                    next_nodes=list(snapshot.next),
                    question=values.get("question") or None,
                    status=values.get("status"),
                )
            )
        return CheckpointListResponse(thread_id=thread_id, checkpoints=summaries)

    async def retrieve_only(
        self, identity: Identity, question: str, *, top_k: int | None = None
    ) -> list[RetrievedChunk]:
        redacted = redact_pii(question).text
        trace_id = new_trace_id()
        with trace_scope(trace_id), telemetry_span("rag.retrieve_only", trace_id=trace_id):
            return await retrieve_chunks(
                self._deps,
                identity,
                redacted,
                top_k=top_k or self._deps.settings.retrieval_top_k,
                config=await self._retrieval_config(),
            )
