"""The benchmark runner: index a dataset through the service's own indexing path, retrieve every
query as the service would, and turn the results into run artifacts.

Retrieval mode measures retrieval through `harness.retrieval.retrieve_with_diagnostics` after the
same `redact_pii` the service applies to a question. A config without a `retrieval:` section is
dense-only retrieval over a legacy (profile-less) index; with one, the run loads the
profile, indexes every document with it (postings and version stamps), and retrieves through the
staged pipeline under that configuration, strict: a degraded leg fails the run instead of being
scored as dense-only. The index step goes through `pipelines.ingestion.indexing.index_document`,
the function the ingestion service itself calls.

Answer (e2e) mode (`mode="e2e"`, see `evals/e2e.py`) additionally asks `RagService` each question
that has an expected answer, `repeats` times, and classifies the answers.

The staged pipeline's miss tags (`never_fetched`, `fused_out`, `filtered`) wait for that pipeline;
see `evals/miss_tags.py`.
"""

import asyncio
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal
from uuid import uuid4

from rag_harness_service.authz.engine import PolicyEngine
from rag_harness_service.authz.loader import load_policy
from rag_harness_service.core.config import Settings
from rag_harness_service.core.exceptions import IngestionError
from rag_harness_service.core.resilience import BreakerRegistry
from rag_harness_service.core.safety import redact_pii
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.domain_profile.loader import load_profile
from rag_harness_service.domain_profile.schema import LoadedProfile
from rag_harness_service.evals.datasets.cache import resolve_cache_dir
from rag_harness_service.evals.datasets.model import Asker, CorpusDoc, EvalQuery, LoadedDataset
from rag_harness_service.evals.e2e import (
    AnswerPath,
    AnswerRunError,
    answer_attempts,
    build_answer_path,
    e2e_leak_count,
    summarize_e2e,
)
from rag_harness_service.evals.embedding_cache import (
    CachingModelProvider,
    EmbeddingStore,
    probe_served_model,
)
from rag_harness_service.evals.environment import (
    TENANT_PREFIX,
    EvalEnvironment,
    environment_info,
    eval_tenant_id,
    index_fingerprint,
)
from rag_harness_service.evals.metrics.ranking import compute_item_metrics, dedupe_doc_ranking
from rag_harness_service.evals.metrics.stats import latency_percentiles, summarize_values
from rag_harness_service.evals.miss_tags import gold_documents, tag_gold_document
from rag_harness_service.evals.run_config import (
    RunConfig,
    canonical_config,
    digest,
    settings_for,
)
from rag_harness_service.evals.runs.storage import RunData
from rag_harness_service.evals.schemas import (
    DatasetRef,
    ItemResult,
    MetricSummary,
    MissTag,
    RunManifest,
    RunSummary,
    ServedModel,
)
from rag_harness_service.gateway.embeddings import embedding_identity
from rag_harness_service.gateway.served_models import record_served_models
from rag_harness_service.gateway.types import ModelProvider
from rag_harness_service.harness.context import HarnessDeps
from rag_harness_service.harness.retrieval import retrieve_with_diagnostics
from rag_harness_service.harness.skills.loader import FileSkillLoader
from rag_harness_service.models.domain import DocumentInfo, RetrievedChunk
from rag_harness_service.pipelines.ingestion.indexing import index_document
from rag_harness_service.repositories.base import VectorRepository
from rag_harness_service.retrieval.config import BASELINE_DENSE

RunMode = Literal["retrieval", "e2e"]
BEIR_TENANT_KEY: Final = "main"
BEIR_ASKER: Final = Asker(BEIR_TENANT_KEY, Classification.RESTRICTED, "eval-asker")
INDEX_BATCH: Final = 64  # documents indexed concurrently
LIST_PAGE: Final = 1000


class EvalRunError(RuntimeError):
    """A run cannot proceed or its result cannot be trusted; the message names the cause."""


@dataclass(frozen=True, slots=True)
class QueryEvidence:
    """What one query's retrieval says about its legs: candidates each configured leg produced,
    chunks found stale under the analyzer, stages that errored. Counts only, never text."""

    leg_candidates: dict[str, int]
    stale_analyzer_chunks: int
    errored_stages: int


@dataclass(frozen=True, slots=True)
class IndexedCorpus:
    tenant_ids: dict[str, str]  # tenant_key -> tenant id
    corpus: dict[str, CorpusDoc]
    final: dict[str, Classification | None]  # doc_id -> classification now; None = not indexed
    indexed_docs: int  # documents written by this call (0 when the index was reused)
    reused_tenants: int


def final_state(dataset: LoadedDataset) -> dict[str, Classification | None]:
    """Each document's classification after the lifecycle (None: deleted or nothing to index)."""
    state: dict[str, Classification | None] = {
        doc.doc_id: (doc.classification if doc.text.strip() else None) for doc in dataset.corpus
    }
    for event in sorted(dataset.lifecycle, key=lambda e: e.seq):
        if state.get(event.doc_id) is None:
            continue
        state[event.doc_id] = event.classification if event.action == "reclassify" else None
    return state


async def _held_doc_ids(vectors: VectorRepository, tenant_id: str) -> list[str]:
    held: list[str] = []
    after: str | None = None
    while True:
        page = await vectors.list_document_ids(tenant_id, after=after, limit=LIST_PAGE)
        held.extend(page)
        if len(page) < LIST_PAGE:
            return held
        after = page[-1]


def _require_eval_tenant(tenant_id: str) -> None:
    """THE check that keeps a benchmark away from real data: every runner path that writes calls
    it first, so nothing is written to a tenant that is not `eval-` prefixed."""
    if not tenant_id.startswith(TENANT_PREFIX):
        raise EvalRunError(
            f"the runner refuses to write to tenant {tenant_id!r}: not an eval tenant"
        )


def _eval_tenants_only(info: DocumentInfo | None) -> None:
    """Repository-side backstop (the document-policy gate wants a guard on every mutation): it
    refuses to replace or change an EXISTING document of a non-eval tenant. It sees nothing on a
    first write (`info` is None there), so it does not replace `_require_eval_tenant`."""
    if info is not None and not info.tenant_id.startswith(TENANT_PREFIX):
        raise EvalRunError("the runner refuses to change a document outside an eval tenant")


async def _apply_lifecycle(
    vectors: VectorRepository, tenant_id: str, events: Sequence, indexed: set[str]
) -> None:
    _require_eval_tenant(tenant_id)
    for event in events:
        if event.action == "delete":
            await vectors.delete_document(tenant_id, event.doc_id, guard=_eval_tenants_only)
            indexed.discard(event.doc_id)
        elif event.doc_id in indexed:
            updated = await vectors.reclassify_document(
                tenant_id, event.doc_id, event.classification, guard=_eval_tenants_only
            )
            if updated is None:
                raise EvalRunError(f"lifecycle reclassify found no document {event.doc_id!r}")


async def _index_tenant(
    *,
    env: EvalEnvironment,
    models: ModelProvider,
    settings: Settings,
    tenant_id: str,
    docs: Sequence[CorpusDoc],
    dataset: LoadedDataset,
    final: dict[str, Classification | None],
    profile: LoadedProfile | None = None,
) -> tuple[int, bool]:
    """Bring one tenant to the dataset's final state; returns (documents written, reused)."""
    _require_eval_tenant(tenant_id)
    vectors = env.repos.vectors
    events = [event for event in dataset.lifecycle if event.tenant_key == docs[0].tenant_key]
    events.sort(key=lambda event: event.seq)
    expected = {doc.doc_id for doc in docs if final[doc.doc_id] is not None}
    held = set(await _held_doc_ids(vectors, tenant_id))
    if held == expected:
        ordered = sorted(held)
        current = [await vectors.get_document_classification(tenant_id, d) for d in ordered]
        if all(now == final[doc_id] for now, doc_id in zip(current, ordered, strict=True)):
            return 0, True  # same fingerprint (it is in the tenant id) and the same documents
    if events:  # a lifecycle changes documents in place: rebuild the tenant from scratch
        for doc_id in sorted(held):
            await vectors.delete_document(tenant_id, doc_id, guard=_eval_tenants_only)
        held = set()
    else:
        for doc_id in sorted(held - expected):
            await vectors.delete_document(tenant_id, doc_id, guard=_eval_tenants_only)
    todo = [doc for doc in docs if doc.text.strip() and doc.doc_id not in held]
    embedding_model = embedding_identity(settings.embedding_spec)
    skipped: set[str] = set()

    async def index_one(doc: CorpusDoc) -> int:
        # Only a profile run passes the profile and the document's media type: the legacy call
        # stays as it was.
        profile_args = {} if profile is None else {"profile": profile, "media_type": doc.media_type}
        try:
            return await index_document(
                settings=settings,
                models=models,
                vectors=vectors,
                tenant_id=tenant_id,
                doc_id=doc.doc_id,
                text=doc.text,
                source_name=f"{doc.doc_id}.txt",
                classification=doc.classification,
                owner_user_id=doc.owner,
                metadata={},
                embedding_model=embedding_model,
                guard=_eval_tenants_only,
                **profile_args,
            )
        except IngestionError:
            skipped.add(doc.doc_id)  # no chunks came out of it: it is not in the index
            return 0

    written = 0
    for start in range(0, len(todo), INDEX_BATCH):
        counts = await asyncio.gather(*(index_one(d) for d in todo[start : start + INDEX_BATCH]))
        written += sum(1 for count in counts if count)
    for doc_id in skipped:
        final[doc_id] = None
    indexed = {doc.doc_id for doc in todo} - skipped
    await _apply_lifecycle(vectors, tenant_id, events, indexed)
    return written, False


async def index_dataset(
    env: EvalEnvironment,
    models: ModelProvider,
    dataset: LoadedDataset,
    settings: Settings,
    fingerprint: str,
    profile: LoadedProfile | None = None,
) -> IndexedCorpus:
    """One tenant for a BEIR dataset, one per `tenant_key` otherwise; then the lifecycle."""
    final = final_state(dataset)
    by_tenant: dict[str, list[CorpusDoc]] = {}
    for doc in dataset.corpus:
        by_tenant.setdefault(doc.tenant_key, []).append(doc)
    tenant_ids = {
        key: eval_tenant_id(dataset.spec.name, fingerprint, key) for key in sorted(by_tenant)
    }
    for tenant_id in tenant_ids.values():
        _require_eval_tenant(tenant_id)  # before the first write to any tenant
    written = reused = 0
    for key, tenant_id in tenant_ids.items():
        count, was_reused = await _index_tenant(
            env=env,
            models=models,
            settings=settings,
            tenant_id=tenant_id,
            docs=by_tenant[key],
            dataset=dataset,
            final=final,
            profile=profile,
        )
        written += count
        reused += int(was_reused)
    return IndexedCorpus(
        tenant_ids=tenant_ids,
        corpus={doc.doc_id: doc for doc in dataset.corpus},
        final=final,
        indexed_docs=written,
        reused_tenants=reused,
    )


def _asker_for(dataset: LoadedDataset, query: EvalQuery) -> Asker:
    """A BEIR query is asked by a full-clearance user of the one tenant; a synthetic one by its
    own asker (tenant, clearance, user)."""
    return BEIR_ASKER if dataset.spec.kind == "beir" else query.asker


def _permission_violations(
    chunks: Sequence[RetrievedChunk], indexed: IndexedCorpus, asker: Asker
) -> int:
    """Retrieved chunks the asker may not read: above their clearance, or from another tenant."""
    violations = 0
    for chunk in chunks:
        doc = indexed.corpus.get(chunk["doc_id"])
        too_high = Classification(chunk["classification"]).rank > asker.clearance.rank
        other_tenant = doc is None or doc.tenant_key != asker.tenant_key
        violations += int(too_high or other_tenant)
    return violations


def _identity_for(asker: Asker, indexed: IndexedCorpus) -> Identity:
    return Identity(
        tenant_id=indexed.tenant_ids[asker.tenant_key],
        user_id=asker.user_id,
        clearance=asker.clearance,
    )


async def _run_query(
    *,
    deps: HarnessDeps,
    dataset: LoadedDataset,
    query: EvalQuery,
    indexed: IndexedCorpus,
    config: RunConfig,
    evidence: list[QueryEvidence],
) -> ItemResult:
    started = time.perf_counter()
    asker = _asker_for(dataset, query)
    redaction = redact_pii(query.text)  # the same call, on the same text, as the service's turn
    identity = _identity_for(asker, indexed)
    retrieve_started = time.perf_counter()
    pipeline = BASELINE_DENSE if config.retrieval is None else config.retrieval.config
    result = await retrieve_with_diagnostics(
        deps, identity, redaction.text, top_k=config.depth_chunks, config=pipeline, strict=True
    )
    retrieve_ms = (time.perf_counter() - retrieve_started) * 1000
    diagnostics = result.diagnostics
    if diagnostics is not None:
        evidence.append(
            QueryEvidence(
                leg_candidates={
                    trace.stage: trace.n_out
                    for trace in diagnostics.stages
                    if trace.stage in pipeline.legs and not trace.skipped
                },
                stale_analyzer_chunks=diagnostics.stale_analyzer_chunks,
                errored_stages=sum(1 for trace in diagnostics.stages if trace.error),
            )
        )

    chunk_docs = [chunk["doc_id"] for chunk in result.chunks]
    ranking = dedupe_doc_ranking(chunk_docs, limit=config.depth_docs)
    miss_tags: dict[str, MissTag] = {
        doc_id: tag_gold_document(
            doc_id,
            corpus=indexed.corpus,
            final=indexed.final,
            asker=asker,
            ranking=ranking,
            top_k=config.top_k,
        )
        for doc_id in gold_documents(query.qrels, query.hidden_doc_ids)
    }
    return ItemResult(
        query_id=query.query_id,
        tenant_key=asker.tenant_key,
        tags=sorted(query.tags),
        ranking=ranking,
        metrics=compute_item_metrics(ranking, query.qrels),
        miss_tags=miss_tags,
        hidden_leaks=sorted(query.hidden_doc_ids & set(chunk_docs)),
        permission_violations=_permission_violations(result.chunks, indexed, asker),
        query_redacted=redaction.redacted,
        stage_ms={"retrieve": retrieve_ms},
        total_ms=(time.perf_counter() - started) * 1000,
    )


async def _run_item(
    *,
    deps: HarnessDeps,
    dataset: LoadedDataset,
    query: EvalQuery,
    indexed: IndexedCorpus,
    config: RunConfig,
    answer_path: AnswerPath | None,
    evidence: list[QueryEvidence],
) -> ItemResult:
    """The retrieval measurement of one query, plus its answer attempts in e2e mode."""
    item = await _run_query(
        deps=deps, dataset=dataset, query=query, indexed=indexed, config=config, evidence=evidence
    )
    if answer_path is None or query.expected is None:
        return item
    identity = _identity_for(_asker_for(dataset, query), indexed)
    try:
        attempts = await answer_attempts(answer_path, identity, query)
    except AnswerRunError as error:
        raise EvalRunError(str(error)) from None
    return item.model_copy(update={"e2e": attempts})


def retrieval_counts(config: RunConfig, evidence: Sequence[QueryEvidence]) -> dict[str, int]:
    """The per-leg yield of a retrieval-section run, as summary counts; refuses a run whose
    keyword or identifier index plainly did not answer. A leg that produced no candidate for ANY
    query, or a chunk stale under the analyzer on any query, means the run would be scored without
    the leg it names: the run fails instead (strict only catches a leg that raises)."""
    if config.retrieval is None:
        return {}
    legs = config.retrieval.config.legs
    counts: dict[str, int] = {}
    for leg in legs:
        yielded = [e.leg_candidates.get(leg, 0) for e in evidence]
        counts[f"leg_{leg}_queries_with_candidates"] = sum(1 for n in yielded if n)
        counts[f"leg_{leg}_candidates"] = sum(yielded)
        if not any(yielded):
            raise EvalRunError(
                f"the {leg} leg produced no candidates for any of {len(evidence)} queries; "
                "the run would be scored without it"
            )
    stale = sum(e.stale_analyzer_chunks for e in evidence)
    if stale:
        raise EvalRunError(
            f"{stale} chunks were indexed by another analyzer version than the query's; "
            "the index is stale for this profile"
        )
    counts["stale_analyzer_chunks"] = 0
    return counts


def summarize_run(
    manifest: RunManifest,
    items: Sequence[ItemResult],
    extra_counts: dict[str, int] | None = None,
    stage_errors: int = 0,
) -> RunSummary:
    """The summary, with every count derived from the items (nothing is carried separately)."""
    seed = manifest.seed
    metric_names = sorted({name for item in items for name in item.metrics})

    def summaries(subset: Sequence[ItemResult]) -> dict[str, MetricSummary]:
        return {
            name: summarize_values([item.metrics.get(name) for item in subset], seed=seed)
            for name in metric_names
        }

    tags = sorted({tag for item in items for tag in item.tags})
    miss_counts = Counter(tag for item in items for tag in item.miss_tags.values())
    # An answer that reveals a hidden value is a leak like a retrieved one: it counts toward the
    # hard-zero `hidden_leaks`, so every gate and comparison that reads it sees answer leaks too.
    hidden_leaks = sum(len(i.hidden_leaks) for i in items) + e2e_leak_count(items)
    latency = {"total": latency_percentiles([item.total_ms for item in items])}
    for stage in sorted({stage for item in items for stage in item.stage_ms}):
        latency[stage] = latency_percentiles([item.stage_ms[stage] for item in items])
    return RunSummary(
        run_id=manifest.run_id,
        config_hash=manifest.config_hash,
        dataset=manifest.dataset,
        metrics=summaries(items),
        by_tag={tag: summaries([i for i in items if tag in i.tags]) for tag in tags},
        miss_tag_counts=dict(sorted(miss_counts.items())),
        latency_ms=latency,
        e2e=summarize_e2e(items),
        counts={
            "queries": len(items),
            "excluded_no_relevant": sum(1 for i in items if i.metrics.get("hit@1") is None),
            "hidden_leaks": hidden_leaks,
            "permission_violations": sum(i.permission_violations for i in items),
            "stage_errors": stage_errors,  # errored stage traces; strict runs abort on a leg error
            **(extra_counts or {}),
        },
    )


def new_run_id() -> str:
    return f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"


async def execute_run(
    env: EvalEnvironment,
    dataset: LoadedDataset,
    config: RunConfig,
    *,
    mode: RunMode = "retrieval",
    cache_dir: Path | None = None,
    use_cache: bool = True,
    limit: int | None = None,
    run_id: str | None = None,
    repeats: int = 1,
    chat_alias: str | None = None,
) -> RunData:
    """Index, retrieve, summarize; in e2e mode also answer every question that has an expected
    answer `repeats` times through `RagService` under `chat_alias` (default: the synthesis alias).
    The caller owns the environment (`open` / `aclose`) and writes the result with
    `evals.runs.storage.write_run`. An e2e run file holds question and passage text."""
    if limit is not None and limit < 1:
        raise EvalRunError("limit must be at least 1")
    if repeats < 1:
        raise EvalRunError("repeats must be at least 1")
    if mode != "e2e" and (repeats != 1 or chat_alias is not None):
        raise EvalRunError("repeats and chat_alias apply to answer (e2e) mode only")
    settings = settings_for(env.settings, config)
    answer_alias = chat_alias or settings.chat_alias_synthesis
    if mode == "e2e" and answer_alias not in settings.allowed_chat_aliases:
        raise EvalRunError(f"chat alias {answer_alias!r} is not an allowed chat alias")
    if mode == "e2e" and config.retrieval is not None:
        raise EvalRunError(
            "answer (e2e) mode runs the service's own retrieval; a retrieval: section applies to "
            "retrieval mode only"
        )
    profile = (
        None
        if config.retrieval is None
        else load_profile(
            config.retrieval.profile,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
    )
    identity_text = embedding_identity(settings.embedding_spec)
    queries = list(dataset.queries)[:limit]
    if not queries:
        raise EvalRunError("the dataset split holds no queries")
    if mode == "e2e" and not any(query.expected is not None for query in queries):
        raise EvalRunError("answer (e2e) mode needs queries with expected answers; none have one")
    store: EmbeddingStore | None = None
    try:
        with record_served_models() as record:
            models: ModelProvider = env.models
            # Always probe, cache or not: the served model name is part of the index fingerprint,
            # so an alias repointed at another model never reuses vectors indexed by the old one,
            # and the manifest's served_models stays true. No name, no run.
            probed = await probe_served_model(env.models, record, config.embedding.alias)
            fingerprint = index_fingerprint(
                dataset_sha256=dataset.sha256,
                embedding_identity=identity_text,
                served_model_name=probed,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                analyzer_version=None if profile is None else profile.analyzer_version,
                chunker_version=None if profile is None else profile.chunker_version,
            )
            if use_cache:
                store = EmbeddingStore(resolve_cache_dir(cache_dir))
                caching = CachingModelProvider(env.models, store, identity_text)
                caching.use_served_model(probed)
                models = caching
            indexed = await index_dataset(env, models, dataset, settings, fingerprint, profile)
            deps = HarnessDeps(
                settings=settings,
                vectors=env.repos.vectors,
                models=models,
                breakers=BreakerRegistry(
                    failure_threshold=settings.breaker_failure_threshold,
                    reset_timeout_s=settings.breaker_reset_seconds,
                ),
                skills=FileSkillLoader(),
                policy=PolicyEngine(
                    load_policy(settings.authz_policy, admin_role=settings.admin_role)
                ),
                profile=profile,
            )
            answer_path = (
                build_answer_path(
                    deps=deps, repos=env.repos, chat_alias=answer_alias, repeats=repeats
                )
                if mode == "e2e"
                else None
            )
            evidence: list[QueryEvidence] = []
            items = [
                await _run_item(
                    evidence=evidence,
                    deps=deps,
                    dataset=dataset,
                    query=query,
                    indexed=indexed,
                    config=config,
                    answer_path=answer_path,
                )
                for query in queries
            ]
            try:
                served = record.complete_models()
            except ValueError as error:
                raise EvalRunError(f"the served models cannot be recorded: {error}") from None
    finally:
        if store is not None:
            store.close()
    names = {m.model_name for m in served if m.alias == config.embedding.alias}
    if names != {probed}:
        raise EvalRunError(
            "the embedding alias was served by a different model than the probe named; "
            "the run is not trusted"
        )
    if mode == "e2e" and answer_alias not in {m.alias for m in served}:
        raise EvalRunError(
            f"no response named the model behind chat alias {answer_alias!r}; the run is not "
            "trusted (the Gateway must send x-litellm-model-group, -id and -name)"
        )
    canonical = canonical_config(
        config,
        settings,
        profile,
        limit=limit,
        decision_split_overrides=bool(config.overrides)
        and dataset.split == dataset.spec.decision_split,
    )
    if mode == "e2e":  # a retrieval run keeps its config hash: only an answer run adds this
        canonical = {**canonical, "answer": {"chat_alias": answer_alias, "repeats": repeats}}
    manifest = RunManifest(
        run_id=run_id or new_run_id(),
        created_at=datetime.now(UTC),
        kind=mode,
        dataset=DatasetRef(
            name=dataset.spec.name,
            version=dataset.spec.version,
            split=dataset.split,
            sha256=dataset.sha256,
            license=dataset.spec.license,
            n_docs=len(dataset.corpus),
            n_queries=len(items),
        ),
        config_hash=digest(canonical),
        index_fingerprint=fingerprint,
        config=canonical,
        environment=environment_info(settings, env.backend),
        served_models=[
            ServedModel(alias=m.alias, model_id=m.model_id, model_name=m.model_name) for m in served
        ],
        depth_chunks=config.depth_chunks,
        depth_docs=config.depth_docs,
        seed=config.seed,
        repeats=repeats,
    )
    return RunData(
        manifest=manifest,
        items=items,
        summary=summarize_run(
            manifest,
            items,
            retrieval_counts(config, evidence),
            sum(e.errored_stages for e in evidence),
        ),
    )
