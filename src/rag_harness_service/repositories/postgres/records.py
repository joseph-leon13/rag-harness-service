"""Postgres traces, feedback, eval dataset and episodic memory (slice R).

Every method runs inside `PostgresDatabase.tenant_tx`: row-level security then confines it to one
tenant even if a query forgot its tenant predicate. The in-memory repositories are the reference
semantics; the contract tests run both."""

from typing import TYPE_CHECKING, Any

from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb

from rag_harness_service.core.exceptions import CandidateNotPendingError, unavailable
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import (
    Episode,
    EvalExample,
    FeedbackCandidateState,
    FeedbackRecord,
    TraceRecord,
)
from rag_harness_service.repositories.base import (
    EpisodicMemoryRepository,
    EvalDatasetRepository,
    FeedbackRepository,
    TraceRepository,
)

if TYPE_CHECKING:
    from rag_harness_service.repositories.postgres.database import PostgresDatabase

MAX_EPISODES_PER_USER = 200

_TRACE_COLUMNS = (
    "trace_id, tenant_id, user_id, thread_id, question, effective_question, retrieved_doc_ids, "
    "retrieved_chunk_ids, answer, model_alias, model_id, prompt_version, skill_name, "
    "skill_version, execution_modes, citations_verified, unknown_citations, origin, "
    "max_classification, created_at, retrieval_config_hash, retrieval_diagnostics, "
    "source_doc_ids"
)
_FEEDBACK_COLUMNS = (
    "feedback_id, tenant_id, user_id, trace_id, rating, comment, corrected_answer, "
    "candidate_state, reviewed_by, reviewed_at, created_at"
)
_EVAL_COLUMNS = "example_id, tenant_id, question, relevant_doc_ids, reference_answer, "
_EVAL_COLUMNS += "source_feedback_id"


def _trace_from_row(row: dict[str, Any]) -> TraceRecord:
    max_classification = row["max_classification"]
    return TraceRecord(
        trace_id=row["trace_id"],
        tenant_id=row["tenant_id"],
        user_id=row["user_id"],
        thread_id=row["thread_id"],
        question=row["question"],
        effective_question=row["effective_question"],
        retrieved_doc_ids=tuple(row["retrieved_doc_ids"]),
        retrieved_chunk_ids=tuple(row["retrieved_chunk_ids"]),
        answer=row["answer"],
        model_alias=row["model_alias"],
        model_id=row["model_id"],
        prompt_version=row["prompt_version"],
        skill_name=row["skill_name"],
        skill_version=row["skill_version"],
        execution_modes=tuple(row["execution_modes"]),
        citations_verified=row["citations_verified"],
        unknown_citations=tuple(row["unknown_citations"]),
        origin=row["origin"],
        created_at=row["created_at"],
        max_classification=None
        if max_classification is None
        else Classification(max_classification),
        retrieval_config_hash=row["retrieval_config_hash"],
        retrieval_diagnostics=row["retrieval_diagnostics"],
        source_doc_ids=tuple(row["source_doc_ids"]),
    )


def _feedback_from_row(row: dict[str, Any]) -> FeedbackRecord:
    state = row["candidate_state"]
    return FeedbackRecord(
        feedback_id=row["feedback_id"],
        tenant_id=row["tenant_id"],
        user_id=row["user_id"],
        trace_id=row["trace_id"],
        rating=row["rating"],
        comment=row["comment"],
        corrected_answer=row["corrected_answer"],
        candidate_state=None if state is None else FeedbackCandidateState(state),
        created_at=row["created_at"],
        reviewed_by=row["reviewed_by"],
        reviewed_at=row["reviewed_at"],
    )


def _example_from_row(row: dict[str, Any]) -> EvalExample:
    return EvalExample(
        example_id=row["example_id"],
        tenant_id=row["tenant_id"],
        question=row["question"],
        relevant_doc_ids=tuple(row["relevant_doc_ids"]),
        reference_answer=row["reference_answer"],
        source_feedback_id=row["source_feedback_id"],
    )


_INSERT_EXAMPLE = (
    "INSERT INTO rag.eval_examples (tenant_id, example_id, question, relevant_doc_ids, "
    "reference_answer, source_feedback_id) VALUES (%s, %s, %s, %s, %s, %s)"
)


def _example_params(example: EvalExample) -> tuple[Any, ...]:
    return (
        example.tenant_id,
        example.example_id,
        example.question,
        list(example.relevant_doc_ids),
        example.reference_answer,
        example.source_feedback_id,
    )


class PostgresTraceRepository(TraceRepository):
    """Append-only for rag_app (no UPDATE grant); a repeated save is a silent no-op."""

    def __init__(self, db: "PostgresDatabase") -> None:
        self._db = db

    async def save(self, record: TraceRecord) -> None:
        # First write wins, like the in-memory reference; concurrent saves of one id cannot raise.
        async with self._db.tenant_tx(record.tenant_id) as cur:
            await cur.execute(
                f"INSERT INTO rag.traces ({_TRACE_COLUMNS}) VALUES "
                f"({', '.join(['%s'] * len(_TRACE_COLUMNS.split(', ')))}) "
                "ON CONFLICT (tenant_id, trace_id) DO NOTHING",
                (
                    record.trace_id,
                    record.tenant_id,
                    record.user_id,
                    record.thread_id,
                    record.question,
                    record.effective_question,
                    list(record.retrieved_doc_ids),
                    list(record.retrieved_chunk_ids),
                    record.answer,
                    record.model_alias,
                    record.model_id,
                    record.prompt_version,
                    record.skill_name,
                    record.skill_version,
                    list(record.execution_modes),
                    record.citations_verified,
                    list(record.unknown_citations),
                    record.origin,
                    None if record.max_classification is None else record.max_classification.value,
                    record.created_at,
                    record.retrieval_config_hash,
                    None
                    if record.retrieval_diagnostics is None
                    else Jsonb(dict(record.retrieval_diagnostics)),
                    list(record.source_doc_ids),
                ),
            )

    async def get(self, tenant_id: str, trace_id: str) -> TraceRecord | None:
        async with self._db.tenant_tx(tenant_id) as cur:
            await cur.execute(
                f"SELECT {_TRACE_COLUMNS} FROM rag.traces WHERE tenant_id = %s AND trace_id = %s",
                (tenant_id, trace_id),
            )
            row = await cur.fetchone()
        return None if row is None else _trace_from_row(row)

    async def list_for_thread(self, tenant_id: str, thread_id: str) -> list[TraceRecord]:
        async with self._db.tenant_tx(tenant_id) as cur:
            await cur.execute(
                f"SELECT {_TRACE_COLUMNS} FROM rag.traces WHERE tenant_id = %s AND thread_id = %s "
                "ORDER BY created_at, trace_id",  # trace_id is COLLATE "C": codepoint order
                (tenant_id, thread_id),
            )
            return [_trace_from_row(row) for row in await cur.fetchall()]

    async def thread_source_doc_ids(
        self, tenant_id: str, user_id: str, thread_id: str, *, through: str | None = None
    ) -> frozenset[str]:
        async with self._db.tenant_tx(tenant_id) as cur:
            await cur.execute(
                "SELECT trace_id, retrieved_doc_ids, source_doc_ids FROM rag.traces "
                "WHERE tenant_id = %s AND user_id = %s AND thread_id = %s "
                "ORDER BY created_at, trace_id",  # trace_id is COLLATE "C": codepoint order
                (tenant_id, user_id, thread_id),
            )
            turns = await cur.fetchall()
        if through is not None:
            ids = [row["trace_id"] for row in turns]
            if through not in ids:
                raise ValueError(f"unknown trace for this thread and user: {through}")
            turns = turns[: ids.index(through) + 1]
        return frozenset(
            doc_id
            for row in turns
            for doc_id in (*row["retrieved_doc_ids"], *row["source_doc_ids"])
        )


class PostgresEvalDatasetRepository(EvalDatasetRepository):
    def __init__(self, db: "PostgresDatabase") -> None:
        self._db = db

    async def list_for_tenant(self, tenant_id: str) -> list[EvalExample]:
        async with self._db.tenant_tx(tenant_id) as cur:
            await cur.execute(
                f"SELECT {_EVAL_COLUMNS} FROM rag.eval_examples WHERE tenant_id = %s ORDER BY seq",
                (tenant_id,),
            )
            return [_example_from_row(row) for row in await cur.fetchall()]

    async def add(self, example: EvalExample) -> None:
        try:
            async with self._db.tenant_tx(example.tenant_id) as cur:
                await cur.execute(_INSERT_EXAMPLE, _example_params(example))
        except UniqueViolation:
            raise ValueError(f"eval example already exists: {example.example_id}") from None


class PostgresFeedbackRepository(FeedbackRepository):
    def __init__(self, db: "PostgresDatabase") -> None:
        self._db = db

    async def add(self, record: FeedbackRecord) -> None:
        try:
            async with self._db.tenant_tx(record.tenant_id) as cur:
                await cur.execute(
                    f"INSERT INTO rag.feedback ({_FEEDBACK_COLUMNS}) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    (
                        record.feedback_id,
                        record.tenant_id,
                        record.user_id,
                        record.trace_id,
                        record.rating,
                        record.comment,
                        record.corrected_answer,
                        None if record.candidate_state is None else record.candidate_state.value,
                        record.reviewed_by,
                        record.reviewed_at,
                        record.created_at,
                    ),
                )
        except UniqueViolation:
            raise ValueError(f"feedback already exists: {record.feedback_id}") from None

    async def get(self, tenant_id: str, feedback_id: str) -> FeedbackRecord | None:
        async with self._db.tenant_tx(tenant_id) as cur:
            await cur.execute(
                f"SELECT {_FEEDBACK_COLUMNS} FROM rag.feedback "
                "WHERE tenant_id = %s AND feedback_id = %s",
                (tenant_id, feedback_id),
            )
            row = await cur.fetchone()
        return None if row is None else _feedback_from_row(row)

    async def list_for_tenant(
        self, tenant_id: str, *, candidate_state: FeedbackCandidateState | None = None
    ) -> list[FeedbackRecord]:
        async with self._db.tenant_tx(tenant_id) as cur:
            await cur.execute(
                f"SELECT {_FEEDBACK_COLUMNS} FROM rag.feedback WHERE tenant_id = %s "
                "AND (%s::text IS NULL OR candidate_state = %s::text) ORDER BY seq",
                (
                    tenant_id,
                    None if candidate_state is None else candidate_state.value,
                    None if candidate_state is None else candidate_state.value,
                ),
            )
            return [_feedback_from_row(row) for row in await cur.fetchall()]

    async def resolve_candidate(
        self,
        tenant_id: str,
        feedback_id: str,
        *,
        decision: FeedbackCandidateState,
        reviewer_id: str,
        example: EvalExample | None,
    ) -> FeedbackRecord:
        approved = decision is FeedbackCandidateState.APPROVED
        if not approved and decision is not FeedbackCandidateState.REJECTED:
            raise ValueError("decision must be APPROVED or REJECTED")
        if approved and example is None:
            raise ValueError("an approval needs the eval example to insert")
        if not approved and example is not None:
            raise ValueError("a rejection must not carry an eval example")
        if example is not None and (
            example.tenant_id != tenant_id or example.source_feedback_id != feedback_id
        ):
            raise ValueError("eval example must belong to this tenant and source feedback")
        async with self._db.tenant_tx(tenant_id) as cur:
            # The compare-and-set: of two concurrent reviews the second blocks on the row lock,
            # re-checks the WHERE under READ COMMITTED, matches nothing and loses.
            await cur.execute(
                "UPDATE rag.feedback SET candidate_state = %s, reviewed_by = %s, "
                "reviewed_at = now() WHERE tenant_id = %s AND feedback_id = %s "
                f"AND candidate_state = %s RETURNING {_FEEDBACK_COLUMNS}",
                (
                    decision.value,
                    reviewer_id,
                    tenant_id,
                    feedback_id,
                    FeedbackCandidateState.PENDING_REVIEW.value,
                ),
            )
            row = await cur.fetchone()
            if row is None:
                await cur.execute(
                    "SELECT 1 FROM rag.feedback WHERE tenant_id = %s AND feedback_id = %s",
                    (tenant_id, feedback_id),
                )
                if await cur.fetchone() is None:
                    raise unavailable("feedback", feedback_id)
                raise CandidateNotPendingError("feedback candidate is not pending review")
            if example is not None:
                # Same transaction: a duplicate example rolls the state change back too.
                try:
                    await cur.execute(_INSERT_EXAMPLE, _example_params(example))
                except UniqueViolation:
                    raise ValueError(f"eval example already exists: {example.example_id}") from None
        return _feedback_from_row(row)


class PostgresEpisodicMemory(EpisodicMemoryRepository):
    def __init__(
        self, db: "PostgresDatabase", *, max_per_user: int = MAX_EPISODES_PER_USER
    ) -> None:
        self._db = db
        self._max_per_user = max(0, max_per_user)

    async def record(self, episode: Episode) -> None:
        async with self._db.tenant_tx(episode.tenant_id) as cur:
            # One writer per (tenant, user) at a time keeps the trim exact under concurrency.
            await cur.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended('episodes:' || %s || ':' || %s, 0))",
                (episode.tenant_id, episode.user_id),
            )
            await cur.execute(
                "INSERT INTO rag.episodes (tenant_id, user_id, thread_id, trace_id, question, "
                "answer, created_at) VALUES (%s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (tenant_id, user_id, trace_id) DO NOTHING",
                (
                    episode.tenant_id,
                    episode.user_id,
                    episode.thread_id,
                    episode.trace_id,
                    episode.question,
                    episode.answer,
                    episode.created_at,
                ),
            )
            await cur.execute(
                "DELETE FROM rag.episodes WHERE tenant_id = %s AND user_id = %s AND seq NOT IN "
                "(SELECT seq FROM rag.episodes WHERE tenant_id = %s AND user_id = %s "
                "ORDER BY seq DESC LIMIT %s)",
                (
                    episode.tenant_id,
                    episode.user_id,
                    episode.tenant_id,
                    episode.user_id,
                    self._max_per_user,
                ),
            )

    async def recent(self, tenant_id: str, user_id: str, *, limit: int = 5) -> list[Episode]:
        if limit < 1:
            return []
        async with self._db.tenant_tx(tenant_id) as cur:
            await cur.execute(
                "SELECT tenant_id, user_id, thread_id, trace_id, question, answer, created_at "
                "FROM rag.episodes WHERE tenant_id = %s AND user_id = %s "
                "ORDER BY seq DESC LIMIT %s",
                (tenant_id, user_id, limit),
            )
            return [Episode(**row) for row in await cur.fetchall()]
