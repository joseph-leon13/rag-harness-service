"""Twin-world leakage harness.

Two worlds are built for the same caller. World V holds only the documents the caller may see.
World H holds those same documents PLUS documents hidden from the caller along one dimension
(a higher classification, another tenant, a department or region the caller does not hold, a gate
tag the caller does not hold). If
authorization is airtight, the caller cannot tell the worlds apart: every observation (chunk and
document ids, scores, fused scores, per-leg ranks, confidence, modes, diagnostics apart from
timings, the exact messages sent to the chat model, the answer, citations, the approval decision)
is identical. Any difference is a leak, including a leak into the prompt that never reaches the
answer, or a hidden document shifting a lexical statistic.

A dimension is data: add an entry to `DIMENSIONS` (the caller, where visible documents live, where
hidden ones live) and every scenario and every test that parametrizes over `DIMENSIONS` covers it.
Scenarios are the adversarial corpora and queries, independent of the dimension.

Observations are plain dicts. Scores are compared with `==` (bit-equal on the memory backend).

What is covered, and where (all files in this directory):
- retrieval pipeline (memory): pipeline output, each candidate leg's own ranked chunk ids and
  NATIVE scores (cosine, BM25, identifier match counts, so a shifted BM25 statistic is visible even
  though fusion only uses ranks), the stale counts, the parent-block read and `retrieve_only`;
- retrieval pipeline (Postgres): the same observation on real Postgres, scores at 1e-12 relative
  tolerance (test_leakage_invariance_postgres.py);
- answering paths (memory): query, stream, approval, and multi-turn threads with resume, rewind
  (replay and fork) and the checkpoint listing, including the exact chat-model messages
  (leakage_state.py);
- history compaction, approval with an edited question and a declined approval (memory);
- the shipped default configuration (lexical on, identifier off): retrieval pipeline only;
- feedback, the review queue and retrieval-only eval runs (memory, service level);
- job status across the hiding dimensions (a documented residual, pinned on both backends).
Every registered mutant has a detecting test (test_leakage_mutants.py).
Documents are written through real ingestion; only states ingestion never produces (another
embedding model, an old analyzer stamp, a parent block) are written to the repository.

Blind spots (not covered here): conversations, feedback, review and eval runs on Postgres; the
dense-only configuration on Postgres; full (answering) eval runs and the LLM judge; the "held
attribute" direction (a caller who DOES hold the attribute sees the document: tests/contract);
timing. The hidden-vs-missing byte comparison for document, thread and candidate ids lives in
tests/authz. BM25 statistics are mutation-proven for documents hidden by classification and by
attributes: tenant scoping is a separate predicate, so another tenant's documents cannot reach a
tenant's statistics through the scope.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, is_dataclass
from dataclasses import fields as dataclass_fields
from typing import Any

from rag_harness_service.authz.predicate import DocAttributes
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.gateway.embeddings import embedding_identity
from rag_harness_service.harness.retrieval import retrieve_with_diagnostics
from rag_harness_service.models.domain import ChunkRecord, JobStatus, ParentBlock
from rag_harness_service.repositories import memory_lexical
from rag_harness_service.repositories.memory import (
    InMemoryBlobStore,
    InMemoryJobRepository,
    InMemoryVectorRepository,
)
from rag_harness_service.repositories.memory_scope import visible_entries
from rag_harness_service.retrieval.config import resolve_retrieval_config
from rag_harness_service.retrieval.contracts import RetrievalRequest
from rag_harness_service.retrieval.deps import RetrievalDeps
from rag_harness_service.retrieval.lexical.analyzer import ProfileAnalyzer
from rag_harness_service.retrieval.stages.legs import DenseLeg, IdentifierLeg, LexicalLeg
from rag_harness_service.retrieval.stages.query import QueryStage
from rag_harness_service.schemas.rag import QueryRequest, ResumeRequest
from rag_harness_service.services.ingestion import IngestionService
from tests.authzhelpers import default_engine, scope_for
from tests.harness.conftest import Stack
from tests.retrievalhelpers import tech_profile

CALLER_TENANT = "svc"
OTHER_TENANT = "elsewhere"
CALLER = Identity(tenant_id=CALLER_TENANT, user_id="bob", clearance=Classification.INTERNAL)

# Keys that legitimately differ between two otherwise identical runs.
VOLATILE_KEYS = frozenset({"total_ms", "duration_ms", "trace_id", "turn_id"})


# ---------------------------------------------------------------------------------- dimensions


@dataclass(frozen=True)
class Placement:
    """Where a document is stored: its tenant, its classification and its attributes."""

    tenant_id: str
    classification: Classification
    department: str | None = None
    region: str | None = None
    tags: frozenset[str] = frozenset()

    @property
    def uploader(self) -> Identity:
        """Holds exactly the placement's attributes: a caller may only write what it can read."""
        return Identity(
            tenant_id=self.tenant_id,
            user_id="uploader",
            clearance=Classification.RESTRICTED,
            departments=frozenset({self.department} if self.department else ()),
            regions=frozenset({self.region} if self.region else ()),
            tags=self.tags,
        )


@dataclass(frozen=True)
class Dimension:
    """One axis along which a document can be hidden from `caller`."""

    name: str
    caller: Identity
    visible: Placement
    hidden: tuple[Placement, ...]  # hidden documents are spread round-robin over these


DIMENSIONS: dict[str, Dimension] = {
    "classification": Dimension(
        name="classification",
        caller=CALLER,
        visible=Placement(CALLER_TENANT, Classification.INTERNAL),
        hidden=(
            Placement(CALLER_TENANT, Classification.CONFIDENTIAL),
            Placement(CALLER_TENANT, Classification.RESTRICTED),
        ),
    ),
    "tenant": Dimension(
        name="tenant",
        caller=CALLER,
        visible=Placement(CALLER_TENANT, Classification.INTERNAL),
        # classification is readable by the caller: only the tenant hides these
        hidden=(
            Placement(OTHER_TENANT, Classification.INTERNAL),
            Placement(OTHER_TENANT, Classification.PUBLIC),
        ),
    ),
    # the caller holds no department, region or tag: classification is readable, only the
    # attribute hides these (round-robin over values the caller does not hold)
    "department": Dimension(
        name="department",
        caller=CALLER,
        visible=Placement(CALLER_TENANT, Classification.INTERNAL),
        hidden=(
            Placement(CALLER_TENANT, Classification.INTERNAL, department="sales"),
            Placement(CALLER_TENANT, Classification.PUBLIC, department="legal"),
        ),
    ),
    "region": Dimension(
        name="region",
        caller=CALLER,
        visible=Placement(CALLER_TENANT, Classification.INTERNAL),
        hidden=(
            Placement(CALLER_TENANT, Classification.INTERNAL, region="emea"),
            Placement(CALLER_TENANT, Classification.PUBLIC, region="apac"),
        ),
    ),
    "tag_gate": Dimension(
        name="tag_gate",
        caller=CALLER,
        visible=Placement(CALLER_TENANT, Classification.INTERNAL),
        hidden=(
            Placement(CALLER_TENANT, Classification.INTERNAL, tags=frozenset({"legal-hold"})),
            Placement(CALLER_TENANT, Classification.PUBLIC, tags=frozenset({"hr-only", "plain"})),
        ),
    ),
}

# What a caller holding every hidden attribute above would claim: a mutant that "forgets" the
# attribute rules reads with this.
ALL_ATTRIBUTES = {
    "departments": frozenset({"sales", "legal"}),
    "regions": frozenset({"emea", "apac"}),
    "tags": frozenset({"legal-hold", "hr-only", "plain"}),
}


# ----------------------------------------------------------------------------------- scenarios


@dataclass(frozen=True)
class Doc:
    doc_id: str
    text: str


@dataclass(frozen=True)
class RawDoc:
    """A document written straight to the repository, to reach states ingestion never produces
    in a fresh world: an embedding of another model, an old analyzer stamp, a parent block."""

    doc_id: str
    text: str
    kind: str  # "stale_embedding" | "stale_analyzer" | "parented"


@dataclass(frozen=True)
class Scenario:
    name: str
    visible: tuple[Doc, ...]
    hidden: tuple[Doc, ...]
    questions: tuple[str, ...]
    visible_raw: tuple[RawDoc, ...] = ()
    hidden_raw: tuple[RawDoc, ...] = ()


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        # the best dense match (cosine 1.0) is hidden; visible docs are only partial matches
        name="best_dense_match_is_hidden",
        visible=(
            Doc("v-finance", "quarterly revenue forecast overview for the finance team"),
            Doc("v-plants", "office plant watering schedule and notes"),
            Doc("v-revenue", "revenue figures were discussed briefly at the meeting"),
        ),
        hidden=(Doc("h-exact", "quarterly revenue forecast margin projections"),),
        questions=("quarterly revenue forecast margin projections", "revenue forecast margin"),
    ),
    Scenario(
        # an exact identifier occurs only in hidden documents
        name="identifier_only_in_hidden",
        visible=(
            Doc("v-guide", "error codes are documented in the troubleshooting guide"),
            Doc("v-retry", "retry the request after a timeout and check the gateway"),
            Doc("v-code", "ERR-2001 means the disk is full so free some space"),
        ),
        hidden=(
            Doc("h-err", "ERR-4031 means the token expired so reissue the token"),
            Doc("h-sku", "stock keeping unit SKU-304 is discontinued"),
        ),
        # the last one has a visible match: the identifier leg's positive control
        questions=("what does ERR-4031 mean", "is SKU-304 still sold", "what does ERR-2001 mean"),
    ),
    Scenario(
        # a rare term: hidden documents would move its document frequency, the corpus size N and
        # the average document length if they were counted by the BM25 statistics
        name="rare_term_shifts_bm25_statistics",
        visible=(
            Doc("v-lag", "zebrafish replica lag alert for the database"),
            Doc("v-cache", "cache index migration notes"),
            Doc("v-worker", "worker queue backup restore procedure"),
        ),
        hidden=(
            Doc("h-z1", "zebrafish zebrafish zebrafish zebrafish zebrafish replica"),
            Doc("h-z2", "zebrafish " + "filler words about nothing " * 20),
            Doc("h-z3", "zebrafish zebrafish replica lag lag lag"),
            Doc("h-long", "unrelated padding " * 40),
        ),
        questions=("zebrafish replica lag", "zebrafish"),
    ),
    Scenario(
        # hidden text that, if counted, would dominate every leg and the fusion
        name="hidden_text_would_dominate_fusion",
        visible=(
            Doc("v-a", "gateway timeout during the payload upload"),
            Doc("v-b", "retry policy for failed requests"),
            Doc("v-c", "ERR-4031 is mentioned in the changelog only once"),
        ),
        hidden=tuple(
            Doc(f"h-dom{index}", "ERR-4031 gateway timeout retry payload ERR-4031 gateway timeout")
            for index in range(8)
        ),
        questions=("ERR-4031 gateway timeout retry payload",),
    ),
    Scenario(
        # hidden documents that are stale (another embedding model, an old analyzer stamp) or hold
        # a parent block: the stale counts and the parent-block read must not see them
        name="stale_and_parented_hidden_documents",
        visible=(
            Doc("v-gw", "gateway timeout during the payload upload"),
            Doc("v-misc", "office plant watering schedule and notes"),
        ),
        hidden=(),
        visible_raw=(
            RawDoc("rv-parented", "gateway retry payload timeout notes", "parented"),
            RawDoc("rv-stale-an", "gateway retry timeout old index", "stale_analyzer"),
            RawDoc("rv-stale-emb", "gateway retry timeout old vectors", "stale_embedding"),
        ),
        hidden_raw=(
            RawDoc("rh-parented", "gateway retry payload timeout", "parented"),
            RawDoc("rh-stale-an", "gateway retry payload timeout stale", "stale_analyzer"),
            RawDoc("rh-stale-emb", "gateway retry payload timeout stale", "stale_embedding"),
        ),
        questions=("gateway retry payload timeout",),
    ),
)


# ---------------------------------------------------------------------------------------- world


@dataclass
class World:
    stack: Stack
    ingestion: IngestionService
    caller: Identity
    scenario: Scenario
    dimension: Dimension
    hidden_present: bool
    ingested: list[str] = field(default_factory=list)

    async def ingest(self, doc: Doc, placement: Placement) -> None:
        job = await self.ingestion.submit(
            placement.uploader,
            filename=f"{doc.doc_id}.txt",
            content=doc.text.encode(),
            classification=placement.classification,
            doc_id=doc.doc_id,
            department=placement.department,
            region=placement.region,
            tags=placement.tags,
        )
        await self.ingestion.wait_idle()
        done = await self.ingestion.get_job(placement.uploader, job.job_id)
        assert done.status is JobStatus.COMPLETED, done
        self.ingested.append(doc.doc_id)

    async def ingest_raw(self, raw: RawDoc, placement: Placement) -> None:
        chunk, parents = raw_chunk(self.stack, raw, placement)
        await self.stack.vectors.upsert_document(
            placement.tenant_id,
            raw.doc_id,
            [chunk],
            owner_user_id="uploader",
            source_name=f"{raw.doc_id}.txt",
            parents=parents,
        )
        self.ingested.append(raw.doc_id)


def raw_chunk(stack: Stack, raw: RawDoc, placement: Placement) -> tuple[ChunkRecord, list]:
    analyzer = ProfileAnalyzer.from_loaded(stack.deps.profile)
    terms, term_count = analyzer.term_frequencies(raw.text)
    current = embedding_identity(stack.settings.embedding_spec)
    stale_embedding = raw.kind == "stale_embedding"
    chunk = ChunkRecord(
        tenant_id=placement.tenant_id,
        doc_id=raw.doc_id,
        chunk_id=f"{raw.doc_id}#00000",
        text=raw.text,
        embedding=(1.0, 0.0, 0.0) if stale_embedding else tuple(stack.embeddings._vec(raw.text)),
        classification=placement.classification,
        embedding_model="old-embedding-model" if stale_embedding else current,
        analyzer_version="old-analyzer" if raw.kind == "stale_analyzer" else analyzer.version,
        terms=terms,
        term_count=term_count,
        identifiers=analyzer.identifiers(raw.text),
        parent_id="p1" if raw.kind == "parented" else None,
        department=placement.department,
        region=placement.region,
        tags=placement.tags,
    )
    parents = [ParentBlock("p1", f"parent block of {raw.doc_id}: {raw.text}")]
    return chunk, parents if raw.kind == "parented" else []


async def build_world(
    stack_factory: Callable[..., Stack],
    dimension: Dimension,
    scenario: Scenario,
    *,
    hidden_present: bool,
    lexical: bool,
    hitl: bool = False,
    identifier: bool | None = None,
    **stack_settings: Any,
) -> World:
    """`lexical=False` is the dense-only configuration; True turns every leg on: the shipped
    hybrid default plus the identifier leg, which is off by default (`identifier=False` with
    `lexical=True` is the shipped default itself). Other keywords go to `stack_factory`."""
    stack = stack_factory(
        hitl=hitl,
        profile=tech_profile(),
        retrieval_lexical_enabled=lexical,
        retrieval_identifier_enabled=lexical if identifier is None else identifier,
        **stack_settings,
    )
    blobs = InMemoryBlobStore()
    ingestion = IngestionService(
        policy=default_engine(),
        settings=stack.settings,
        vectors=stack.vectors,
        jobs=InMemoryJobRepository(uploads=blobs),
        blobs=blobs,
        models=stack.provider,
        breakers=stack.deps.breakers,
        profile=stack.deps.profile,
    )
    world = World(
        stack=stack,
        ingestion=ingestion,
        caller=dimension.caller,
        scenario=scenario,
        dimension=dimension,
        hidden_present=hidden_present,
    )
    for doc in scenario.visible:
        await world.ingest(doc, dimension.visible)
    for raw in scenario.visible_raw:
        await world.ingest_raw(raw, dimension.visible)
    if hidden_present:
        for index, doc in enumerate(scenario.hidden):
            await world.ingest(doc, dimension.hidden[index % len(dimension.hidden)])
        for index, raw in enumerate(scenario.hidden_raw):
            await world.ingest_raw(raw, dimension.hidden[index % len(dimension.hidden)])
    return world


@dataclass
class TwinWorlds:
    visible: World
    hidden: World


async def build_twins(
    stack_factory: Callable[..., Stack],
    dimension: Dimension,
    scenario: Scenario,
    *,
    lexical: bool,
    hitl: bool = False,
    **world_settings: Any,
) -> TwinWorlds:
    common: dict[str, Any] = {"lexical": lexical, "hitl": hitl, **world_settings}
    return TwinWorlds(
        visible=await build_world(
            stack_factory, dimension, scenario, hidden_present=False, **common
        ),
        hidden=await build_world(stack_factory, dimension, scenario, hidden_present=True, **common),
    )


# ----------------------------------------------------------------------------- observations


def scrub(value: Any, drop: frozenset[str] = VOLATILE_KEYS) -> Any:
    """Plain, comparable structure with the `drop` keys removed."""
    if isinstance(value, dict):
        return {k: scrub(v, drop) for k, v in value.items() if k not in drop}
    if isinstance(value, (list, tuple)):
        return [scrub(item, drop) for item in value]
    if hasattr(value, "model_dump"):
        return scrub(value.model_dump(mode="json"), drop)
    if is_dataclass(value) and not isinstance(value, type):
        fields_ = {f.name: getattr(value, f.name) for f in dataclass_fields(value)}
        return scrub({"__type__": type(value).__name__, **fields_}, drop)
    return value


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key in sorted(value):
            out.update(flatten(value[key], f"{prefix}.{key}" if prefix else str(key)))
        return out or {prefix: {}}
    if isinstance(value, list):
        out = {}
        for index, item in enumerate(value):
            out.update(flatten(item, f"{prefix}[{index}]"))
        return out or {prefix: []}
    return {prefix: value}


def differences(left: Any, right: Any) -> list[str]:
    """Every path at which two observations differ ([] means indistinguishable)."""
    a, b = flatten(scrub(left)), flatten(scrub(right))
    missing = object()
    return [
        f"{path}: visible-world={a.get(path, missing)!r} hidden-world={b.get(path, missing)!r}"
        for path in sorted(set(a) | set(b))
        if a.get(path, missing) != b.get(path, missing)
    ]


def message_log(calls: list[list[Any]]) -> list[list[list[str]]]:
    """The exact messages sent to a scripted chat model, per call."""
    return [[[message.type, str(message.content)] for message in call] for call in calls]


async def observe_legs(world: World, question: str, config: Any) -> dict[str, Any]:
    """Each enabled candidate leg run on its own: ordered chunk ids and the leg's NATIVE scores
    (bit-equal) with the dense cosine of every row. Fusion only uses ranks, so a leaked BM25
    statistic can change these scores without changing any fused rank."""
    stack = world.stack
    deps = RetrievalDeps(
        settings=stack.deps.settings,
        vectors=stack.deps.vectors,
        models=stack.deps.models,
        breakers=stack.deps.breakers,
        profile=stack.deps.profile,
    )
    request = RetrievalRequest(
        tenant_id=world.caller.tenant_id,
        scope=stack.deps.policy.scope_for(world.caller),
        question=question,
        top_k=stack.settings.retrieval_top_k,
        config=config,
    )
    query = await QueryStage(deps).process(request)
    legs = [DenseLeg(deps)]
    if config.lexical:
        legs.append(LexicalLeg(deps))
    if config.identifier:
        legs.append(IdentifierLeg(deps))
    observed: dict[str, Any] = {}
    for leg in legs:
        found = await leg.generate(request, query, limit=config.candidate_k)
        observed[leg.name] = {
            "chunk_ids": [c.chunk.chunk_id for c in found],
            "doc_ids": [c.chunk.doc_id for c in found],
            "native_scores": [c.leg_scores[leg.name] for c in found],
            "dense_scores": [c.dense_score for c in found],
        }
    # repository reads that are not legs: stale counts, the parent-block read and the two
    # document reads
    scenario = world.scenario
    raw_ids = [raw.doc_id for raw in (*scenario.visible_raw, *scenario.hidden_raw)]
    keys = [(doc_id, "p1") for doc_id in sorted(set(raw_ids))]
    parents = await stack.vectors.get_parent_blocks(
        world.caller.tenant_id, keys, scope=request.scope
    )
    every_id = sorted(
        d.doc_id
        for d in (
            *scenario.visible,
            *scenario.hidden,
            *scenario.visible_raw,
            *scenario.hidden_raw,
        )
    )
    documents = {}
    for doc_id in every_id:
        info = await stack.vectors.get_visible_document(
            world.caller.tenant_id, doc_id, scope=request.scope
        )
        # the timestamps differ between worlds by construction: compare what the policy sees
        documents[doc_id] = info and [
            info.classification.value,
            info.department,
            info.region,
            sorted(info.tags),
        ]
    observed["repository_reads"] = {
        "documents": documents,
        "visible_doc_ids": sorted(
            await stack.vectors.visible_doc_ids(
                world.caller.tenant_id, every_id, scope=request.scope
            )
        ),
        "parent_blocks": {f"{doc}/{parent}": text for (doc, parent), text in parents.items()},
        "stale_embedding_chunks": await stack.vectors.count_stale_embeddings(
            world.caller.tenant_id,
            embedding_model=query.embedding_model,
            embedding_dim=len(query.embedding),
            scope=request.scope,
        ),
        "stale_analyzer_chunks": await stack.vectors.count_stale_analyzer(
            world.caller.tenant_id,
            analyzer_version=query.analyzer_version,
            embedding_model=query.embedding_model,
            embedding_dim=len(query.embedding),
            scope=request.scope,
        ),
    }
    return observed


async def observe_pipeline(world: World, question: str) -> dict[str, Any]:
    """The retrieval pipeline's full output for the caller (the query path's retrieval step and
    the retrieve-only path), with the ordered chunk ids of every stage and each leg's own scores."""
    stack = world.stack
    config = resolve_retrieval_config(stack.settings, {})
    top_k = stack.settings.retrieval_top_k
    result = await retrieve_with_diagnostics(
        stack.deps, world.caller, question, top_k=top_k, config=config, capture=True
    )
    diagnostics = result.diagnostics
    assert diagnostics is not None
    only = await stack.service.retrieve_only(world.caller, question, top_k=top_k)
    return {
        "chunks": [dict(chunk) for chunk in result.chunks],
        "confidence": result.confidence,
        "stale_embedding_chunks": result.stale_embedding_chunks,
        "config_hash": diagnostics.config_hash,
        "stale_analyzer_chunks": diagnostics.stale_analyzer_chunks,
        "degraded_legs": list(diagnostics.degraded_legs),
        "permission_violations": diagnostics.permission_violations,
        "stages": [
            {
                "stage": trace.stage,
                "n_in": trace.n_in,
                "n_out": trace.n_out,
                "skipped": trace.skipped,
                "error": trace.error,
                "dropped": dict(trace.dropped),
                "ranked_chunk_ids": list(trace.captured or ()),
            }
            for trace in diagnostics.stages
        ],
        "retrieve_only": [dict(chunk) for chunk in only],
        "legs": await observe_legs(world, question, config),
    }


async def observe_answers(world: World, question: str) -> dict[str, Any]:
    """Everything the caller (and the chat model) sees from the answering paths: query, stream and
    the approval decision. A turn stopped at approval is approved and its final answer observed."""
    stack = world.stack
    service = stack.service
    caller = world.caller
    prompts_before = len(stack.synth.calls)

    response = await service.query(caller, QueryRequest(question=question, thread_id="turn-q"))
    observed: dict[str, Any] = {"query": response}
    if response.interrupt is not None:
        observed["query_resumed"] = await service.resume(
            caller, "turn-q", ResumeRequest(approved=True)
        )

    events = await service.open_stream(caller, QueryRequest(question=question, thread_id="turn-s"))
    stream_events = [event async for event in events]
    observed["stream"] = stream_events
    if any(type(event).__name__ == "InterruptEvent" for event in stream_events):
        observed["stream_resumed"] = await service.resume(
            caller, "turn-s", ResumeRequest(approved=True)
        )

    observed["model_calls"] = message_log(stack.synth.calls[prompts_before:])
    observed["fast_model_calls"] = message_log(stack.fast.calls)
    return observed


# ------------------------------------------------------------------------------------- mutants


@contextmanager
def dense_ignores_scope(patcher: Any) -> Iterator[None]:
    """Mutant: the in-memory dense search reads every tenant and every classification."""
    original = InMemoryVectorRepository.search

    async def leaky(self, tenant_id, query_embedding, *, scope, **kwargs):
        hits = []
        for tenant in list(self._store):
            hits.extend(
                await original(
                    self,
                    tenant,
                    query_embedding,
                    scope=scope_for(tenant, **ALL_ATTRIBUTES),
                    **kwargs,
                )
            )
        hits.sort(key=lambda hit: (-hit.score, hit.chunk.chunk_id))
        return hits[: kwargs["top_k"]]

    patcher.setattr(InMemoryVectorRepository, "search", leaky)
    yield


@contextmanager
def lexical_ignores_scope(patcher: Any) -> Iterator[None]:
    """Mutant: the BM25 leg ignores the caller's classification and attributes."""
    lexical = InMemoryVectorRepository.search_lexical

    async def leaky_lexical(self, *args, scope, **kwargs):
        return await lexical(
            self, *args, scope=scope_for(scope.tenant_id, **ALL_ATTRIBUTES), **kwargs
        )

    patcher.setattr(InMemoryVectorRepository, "search_lexical", leaky_lexical)
    yield


@contextmanager
def identifiers_ignore_scope(patcher: Any) -> Iterator[None]:
    """Mutant: the identifier leg ignores the caller's classification and attributes."""
    identifiers = InMemoryVectorRepository.search_identifiers

    async def leaky_identifiers(self, *args, scope, **kwargs):
        return await identifiers(
            self, *args, scope=scope_for(scope.tenant_id, **ALL_ATTRIBUTES), **kwargs
        )

    patcher.setattr(InMemoryVectorRepository, "search_identifiers", leaky_identifiers)
    yield


@contextmanager
def stale_counts_ignore_scope(patcher: Any) -> Iterator[None]:
    """Mutant: both stale counts add up every tenant and every classification."""
    analyzer = InMemoryVectorRepository.count_stale_analyzer
    embeddings = InMemoryVectorRepository.count_stale_embeddings

    async def leaky_analyzer(self, tenant_id, *, scope, **kwargs):
        return sum(
            [
                await analyzer(self, t, scope=scope_for(t, **ALL_ATTRIBUTES), **kwargs)
                for t in list(self._store)
            ]
        )

    async def leaky_embeddings(self, tenant_id, *, scope, **kwargs):
        return sum(
            [
                await embeddings(self, t, scope=scope_for(t, **ALL_ATTRIBUTES), **kwargs)
                for t in list(self._store)
            ]
        )

    patcher.setattr(InMemoryVectorRepository, "count_stale_analyzer", leaky_analyzer)
    patcher.setattr(InMemoryVectorRepository, "count_stale_embeddings", leaky_embeddings)
    yield


@contextmanager
def parents_ignore_scope(patcher: Any) -> Iterator[None]:
    """Mutant: the parent-block read ignores classification and tenant."""
    original = InMemoryVectorRepository.get_parent_blocks

    async def leaky(self, tenant_id, keys, *, scope):
        found: dict = {}
        for tenant in list(self._store):
            found.update(
                await original(self, tenant, keys, scope=scope_for(tenant, **ALL_ATTRIBUTES))
            )
        return found

    patcher.setattr(InMemoryVectorRepository, "get_parent_blocks", leaky)
    yield


def _widened_statistics(patcher: Any, *, count: bool, frequency: bool) -> None:
    """Install a BM25 mutant whose N and average length (`count`) and/or per-term document
    frequency (`frequency`) are computed over every classification, results still filtered."""
    search = memory_lexical.LexicalIndex.search_lexical
    repository_search = InMemoryVectorRepository.search_lexical
    real_idf = memory_lexical.idf
    real_term_score = memory_lexical.term_score
    state: dict[str, Any] = {}

    def widened(self, tenant_id, entries, terms, *, query_embedding, **kwargs):
        everything = memory_lexical._visible_chunks(
            state["entries"],
            analyzer_version=kwargs["analyzer_version"],
            embedding_model=kwargs["embedding_model"],
            embedding_dim=len(query_embedding),
        )
        postings = self._terms[tenant_id]
        state["n"] = len(everything)
        state["avg"] = (
            sum(chunk.term_count or 0 for chunk in everything.values()) / len(everything)
            if everything
            else 0.0
        )
        state["df"] = [
            len(
                {key for member in set(group.members) for key in postings.get(member, {})}
                & set(everything)
            )
            for group in memory_lexical.unique_terms(terms)
        ]
        return search(self, tenant_id, entries, terms, query_embedding=query_embedding, **kwargs)

    def idf(total, document_frequency):
        frequencies = state["df"]
        df = frequencies.pop(0) if frequency and frequencies else document_frequency
        if not frequency and state["df"]:
            state["df"].pop(0)
        return real_idf(state["n"] if count else total, df)

    def term_score(weight, tf, length, average_length, **kwargs):
        return real_term_score(
            weight, tf, length, state["avg"] if count else average_length, **kwargs
        )

    async def stash_every_document(self, tenant_id, terms, **kwargs):
        # the repository filters before the index sees the entries, so the mutant keeps its own
        # unfiltered copy to compute the widened statistics from
        state["entries"] = visible_entries(
            self._store, tenant_id, scope_for(tenant_id, **ALL_ATTRIBUTES)
        )
        return await repository_search(self, tenant_id, terms, **kwargs)

    patcher.setattr(InMemoryVectorRepository, "search_lexical", stash_every_document)
    patcher.setattr(memory_lexical.LexicalIndex, "search_lexical", widened)
    patcher.setattr(memory_lexical, "idf", idf)
    patcher.setattr(memory_lexical, "term_score", term_score)


@contextmanager
def bm25_n_and_avgdl_over_hidden(patcher: Any) -> Iterator[None]:
    """Mutant: BM25's corpus size N and average length count hidden documents."""
    _widened_statistics(patcher, count=True, frequency=False)
    yield


@contextmanager
def bm25_df_over_hidden(patcher: Any) -> Iterator[None]:
    """Mutant: BM25's per-term document frequency counts hidden documents."""
    _widened_statistics(patcher, count=False, frequency=True)
    yield


@contextmanager
def dense_ignores_attributes(patcher: Any) -> Iterator[None]:
    """Mutant: the in-memory dense search applies the classification rule but drops the
    department, region and tag-gate rules (it reads as if the caller held every attribute)."""
    original = InMemoryVectorRepository.search

    async def blind(self, tenant_id, query_embedding, *, scope, **kwargs):
        clearance = max(
            (c for c in Classification if scope.allows(DocAttributes(c))), key=lambda c: c.rank
        )
        wide = scope_for(tenant_id, clearance, **ALL_ATTRIBUTES)
        return await original(self, tenant_id, query_embedding, scope=wide, **kwargs)

    patcher.setattr(InMemoryVectorRepository, "search", blind)
    yield


@dataclass(frozen=True)
class Mutant:
    install: Callable[[Any], Any]  # context manager taking a pytest monkeypatch
    dimensions: tuple[str, ...]  # the dimensions along which the mutation opens a leak
    # scenarios that must each detect it on their own (the one built for the mutation)
    must_detect: tuple[str, ...] = ()
    # False when the leak is not reliably visible in a response or prompt (fusion uses ranks only,
    # so a score shift shows only when it also moves a rank); the pipeline suite, which compares
    # native leg scores and direct repository reads, is the one that must detect it
    reaches_answers: bool = True


ATTRIBUTES = ("department", "region", "tag_gate")
BOTH = ("classification", "tenant", *ATTRIBUTES)
CLASSIFICATION_AND_ATTRIBUTES = ("classification", *ATTRIBUTES)
MUTANTS: dict[str, Mutant] = {
    "dense ignores attribute rules on memory": Mutant(dense_ignores_attributes, ATTRIBUTES),
    "dense ignores scope on memory": Mutant(dense_ignores_scope, BOTH),
    "lexical ignores scope on memory": Mutant(lexical_ignores_scope, CLASSIFICATION_AND_ATTRIBUTES),
    "identifiers ignore scope on memory": Mutant(
        identifiers_ignore_scope, CLASSIFICATION_AND_ATTRIBUTES, ("identifier_only_in_hidden",)
    ),
    "stale counts ignore scope": Mutant(
        stale_counts_ignore_scope, BOTH, ("stale_and_parented_hidden_documents",)
    ),
    "parent blocks ignore scope": Mutant(
        parents_ignore_scope,
        BOTH,
        ("stale_and_parented_hidden_documents",),
        reaches_answers=False,
    ),
    "BM25 N and avgdl over hidden docs": Mutant(
        bm25_n_and_avgdl_over_hidden,
        CLASSIFICATION_AND_ATTRIBUTES,
        ("rare_term_shifts_bm25_statistics",),
        reaches_answers=False,
    ),
    "BM25 df over hidden docs": Mutant(
        bm25_df_over_hidden,
        CLASSIFICATION_AND_ATTRIBUTES,
        ("rare_term_shifts_bm25_statistics",),
        reaches_answers=False,
    ),
}

MUTANT_CASES: list[tuple[str, str]] = [
    (name, dimension) for name, mutant in MUTANTS.items() for dimension in mutant.dimensions
]

ANSWER_MUTANT_CASES = [(n, d) for n, d in MUTANT_CASES if MUTANTS[n].reaches_answers]
