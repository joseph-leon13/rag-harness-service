"""Phase 3 contracts: retrieval config, settings, flags, domain additions, repository surface."""

import dataclasses
import inspect

import pytest
from pydantic import ValidationError

from rag_harness_service.core.flags import (
    FeatureFlags,
    FlagName,
    InMemoryFlagStore,
    default_flag_values,
)
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.core.text import UnstorableTextError
from rag_harness_service.models.domain import (
    ChunkRecord,
    DocumentInfo,
    ExecutionMode,
    IdentifierOccurrence,
    LexicalTerm,
    RetrievedChunk,
    SearchHit,
    TraceRecord,
)
from rag_harness_service.repositories.base import Bm25Params, VectorRepository
from rag_harness_service.repositories.memory import (
    InMemoryTraceRepository,
    InMemoryVectorRepository,
)
from rag_harness_service.repositories.postgres.vector import PostgresVectorRepository
from rag_harness_service.retrieval.config import (
    BASELINE_DENSE,
    RETRIEVAL_CONFIG_VERSION,
    RETRIEVAL_FLAGS,
    RetrievalConfig,
    canonical_json,
    digest,
    resolve_retrieval_config,
)
from rag_harness_service.retrieval.contracts import (
    STAGE_ORDER,
    Candidate,
    RetrievalDiagnostics,
    RetrievalRequest,
)
from tests.fakes import make_settings

ALL = frozenset(Classification)


# ------------------------------------------------------------------------------ RetrievalConfig


def test_the_baseline_is_dense_only_with_the_documented_defaults():
    assert BASELINE_DENSE.legs == ("dense",)
    assert BASELINE_DENSE.canonical() == {
        "version": RETRIEVAL_CONFIG_VERSION,
        "dense": True,
        "lexical": False,
        "identifier": False,
        "candidate_k": 50,
        "rrf_k": 60,
        "bm25_k1": 0.9,
        "bm25_b": 0.4,
        "rerank": "none",
        "near_duplicate_cosine": None,
        "max_chunks_per_doc": None,
        "mmr_lambda": None,
        "collapse_parents": True,
    }


def test_legs_follow_the_enabled_stages_in_a_fixed_order():
    config = RetrievalConfig(dense=False, lexical=True, identifier=True)

    assert config.legs == ("lexical", "identifier")
    assert RetrievalConfig(lexical=True, identifier=True).legs == (
        "dense",
        "lexical",
        "identifier",
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dense": False},
        {"candidate_k": 0},
        {"candidate_k": 1001},
        {"rrf_k": 0},
        {"rrf_k": 1001},
        {"bm25_k1": -0.1},
        {"bm25_k1": 10.1},
        {"bm25_b": -0.1},
        {"bm25_b": 1.1},
        {"near_duplicate_cosine": 0.49},
        {"near_duplicate_cosine": 1.01},
        {"max_chunks_per_doc": 0},
        {"mmr_lambda": -0.1},
        {"mmr_lambda": 1.1},
    ],
)
def test_an_out_of_range_config_is_refused(kwargs):
    with pytest.raises(ValueError):
        RetrievalConfig(**kwargs)


def test_the_config_is_frozen():
    with pytest.raises(AttributeError):
        BASELINE_DENSE.lexical = True  # type: ignore[misc]


def test_the_digest_is_stable_key_order_independent_and_sensitive_to_every_knob():
    assert digest({"a": 1, "b": [1, 2]}) == digest({"b": [1, 2], "a": 1})
    assert len(digest(BASELINE_DENSE.canonical())) == 64
    base = digest(BASELINE_DENSE.canonical())
    for changed in (
        RetrievalConfig(lexical=True),
        RetrievalConfig(identifier=True),
        RetrievalConfig(candidate_k=51),
        RetrievalConfig(rrf_k=61),
        RetrievalConfig(bm25_k1=1.2),
        RetrievalConfig(bm25_b=0.75),
        RetrievalConfig(near_duplicate_cosine=0.95),
        RetrievalConfig(max_chunks_per_doc=2),
        RetrievalConfig(mmr_lambda=0.5),
        RetrievalConfig(collapse_parents=False),
    ):
        assert digest(changed.canonical()) != base


def test_canonical_json_refuses_nan_and_keeps_unicode():
    assert canonical_json({"k": "é"}) == '{"k":"é"}'
    with pytest.raises(ValueError):
        canonical_json({"x": float("nan")})


# -------------------------------------------------------------- settings + flags -> config


def test_default_settings_resolve_to_exactly_the_dense_baseline():
    assert resolve_retrieval_config(make_settings(), {}) == BASELINE_DENSE


def test_settings_turn_stages_on_and_flags_can_only_turn_them_off():
    settings = make_settings(retrieval_lexical_enabled=True, retrieval_identifier_enabled=True)

    assert resolve_retrieval_config(settings, {}).legs == ("dense", "lexical", "identifier")
    off = {FlagName.RETRIEVAL_LEXICAL: False}
    assert resolve_retrieval_config(settings, off).legs == ("dense", "identifier")
    # a flag set True cannot turn a stage ON that the setting leaves off
    on = {name: True for name in RETRIEVAL_FLAGS}
    assert resolve_retrieval_config(make_settings(), on).legs == ("dense",)


def test_the_diversity_flag_drops_all_three_diversity_knobs_together():
    settings = make_settings(
        retrieval_near_duplicate_cosine=0.9,
        retrieval_max_chunks_per_doc=2,
        retrieval_mmr_lambda=0.7,
    )

    on = resolve_retrieval_config(settings, {})
    off = resolve_retrieval_config(settings, {FlagName.RETRIEVAL_DIVERSITY: False})

    assert (on.near_duplicate_cosine, on.max_chunks_per_doc, on.mmr_lambda) == (0.9, 2, 0.7)
    assert (off.near_duplicate_cosine, off.max_chunks_per_doc, off.mmr_lambda) == (None,) * 3


def test_setting_values_flow_into_the_config():
    config = resolve_retrieval_config(
        make_settings(
            retrieval_candidate_k=80,
            retrieval_rrf_k=30,
            retrieval_bm25_k1=1.2,
            retrieval_bm25_b=0.75,
        ),
        {},
    )

    assert (config.candidate_k, config.rrf_k, config.bm25_k1, config.bm25_b) == (80, 30, 1.2, 0.75)


def test_the_profile_default_is_the_builtin_default():
    assert make_settings().domain_profile == "default"


def test_candidate_k_below_top_k_is_refused():
    with pytest.raises(ValidationError, match="RETRIEVAL_CANDIDATE_K must be at least"):
        make_settings(retrieval_candidate_k=4, retrieval_top_k=5)

    assert make_settings(retrieval_candidate_k=5, retrieval_top_k=5).retrieval_candidate_k == 5


@pytest.mark.parametrize(
    "overrides",
    [
        {"retrieval_candidate_k": 0},
        {"retrieval_rrf_k": 1001},
        {"retrieval_bm25_k1": -1.0},
        {"retrieval_bm25_b": 1.5},
        {"retrieval_near_duplicate_cosine": 0.2},
        {"retrieval_max_chunks_per_doc": 0},
        {"retrieval_mmr_lambda": 2.0},
    ],
)
def test_out_of_range_retrieval_settings_are_refused(overrides):
    with pytest.raises(ValidationError):
        make_settings(**overrides)


def test_the_new_flags_are_allowlisted_and_default_on():
    names = {name.value for name in FlagName}

    assert {"retrieval_lexical", "retrieval_identifier", "retrieval_diversity"} <= names
    assert all(default_flag_values(make_settings()).values())


class CountingStore(InMemoryFlagStore):
    def __init__(self) -> None:
        super().__init__()
        self.all_calls = 0
        self.get_calls = 0

    async def all(self):
        self.all_calls += 1
        return await super().all()

    async def get(self, name):
        self.get_calls += 1
        return await super().get(name)


async def test_values_reads_the_store_once_and_applies_defaults_to_unset_names():
    store = CountingStore()
    await store.set(FlagName.RETRIEVAL_LEXICAL, False)
    flags = FeatureFlags(store, {name: True for name in FlagName} | {FlagName.LLM_JUDGE: False})

    values = await flags.values(RETRIEVAL_FLAGS + (FlagName.LLM_JUDGE,))

    assert values == {
        FlagName.RETRIEVAL_LEXICAL: False,  # stored False beats the default True
        FlagName.RETRIEVAL_IDENTIFIER: True,
        FlagName.RETRIEVAL_DIVERSITY: True,
        FlagName.LLM_JUDGE: False,  # unset: the default
    }
    assert (store.all_calls, store.get_calls) == (1, 0)


async def test_values_of_an_unknown_default_is_false_like_is_enabled():
    flags = FeatureFlags(InMemoryFlagStore(), {})

    assert await flags.values([FlagName.RETRIEVAL_LEXICAL]) == {FlagName.RETRIEVAL_LEXICAL: False}
    assert await flags.is_enabled(FlagName.RETRIEVAL_LEXICAL) is False


# ----------------------------------------------------------------------------- domain additions


def test_execution_modes_have_the_documented_values():
    assert ExecutionMode.RETRIEVAL_HYBRID.value == "retrieval_hybrid"
    assert ExecutionMode.RETRIEVAL_STALE_ANALYZER.value == "retrieval_stale_analyzer"
    assert ExecutionMode.RETRIEVAL_DEGRADED.value == "retrieval_degraded"


def test_retrieved_chunk_new_keys_are_optional():
    assert RetrievedChunk.__optional_keys__ == frozenset({"fused_score", "legs", "parent_id"})
    chunk = RetrievedChunk(chunk_id="c", doc_id="d", text="t", score=0.5, classification="public")
    assert set(chunk) == {"chunk_id", "doc_id", "text", "score", "classification"}


def _chunk(**extra) -> ChunkRecord:
    return ChunkRecord(
        tenant_id="t",
        doc_id="d",
        chunk_id="d#00000",
        text="x",
        embedding=(1.0,),
        classification=Classification.PUBLIC,
        embedding_model="m",
        **extra,
    )


def test_to_retrieved_always_reports_the_dense_cosine_never_a_lexical_score():
    dense = SearchHit(chunk=_chunk(), score=0.8, dense_score=0.8).to_retrieved()
    lexical = SearchHit(chunk=_chunk(), score=7.25, dense_score=0.31).to_retrieved()
    legacy = SearchHit(chunk=_chunk(), score=0.4).to_retrieved()

    assert dense["score"] == 0.8
    assert lexical["score"] == 0.31  # the BM25 7.25 must never become the HITL confidence input
    assert legacy["score"] == 0.4


def test_new_dataclass_fields_are_keyword_only_or_defaulted_so_old_constructors_work():
    info = DocumentInfo(
        tenant_id="t",
        doc_id="d",
        owner_user_id="u",
        classification=Classification.PUBLIC,
        source_name="s",
        embedding_model="m",
        embedding_dim=1,
        chunk_count=1,
        created_at=None,
        updated_at=None,
    )
    assert (info.analyzer_version, info.chunker_version) == (None, None)
    new_chunk_fields = {"analyzer_version", "terms", "term_count", "identifiers", "parent_id"}
    fields = {f.name: f for f in dataclasses.fields(ChunkRecord)}
    assert all(fields[name].kw_only for name in new_chunk_fields)


async def test_trace_records_round_trip_the_new_diagnostics_fields_in_memory():
    # Postgres columns arrive with migration 0003 (Phase 0b), which must lift this test into
    # tests/contract: until then the Postgres trace repository does NOT persist these two fields.
    from datetime import UTC, datetime

    repo = InMemoryTraceRepository()
    record = TraceRecord(
        trace_id="tr",
        tenant_id="t",
        user_id="u",
        thread_id="th",
        question="q",
        effective_question="q",
        retrieved_doc_ids=(),
        retrieved_chunk_ids=(),
        answer="a",
        model_alias="smart",
        model_id=None,
        prompt_version="v1",
        skill_name=None,
        skill_version=None,
        execution_modes=(),
        citations_verified=True,
        unknown_citations=(),
        origin="api",
        created_at=datetime.now(UTC),
        retrieval_config_hash="abc",
        retrieval_diagnostics={"total_ms": 1.5, "stages": []},
    )

    await repo.save(record)

    saved = await repo.get("t", "tr")
    assert (saved.retrieval_config_hash, saved.retrieval_diagnostics) == (
        "abc",
        {"total_ms": 1.5, "stages": []},
    )
    defaults = {f.name: f.default for f in dataclasses.fields(TraceRecord)}
    assert defaults["retrieval_config_hash"] is None
    assert defaults["retrieval_diagnostics"] is None


# ------------------------------------------------------------------------- retrieval contracts


def test_stage_order_names_every_stage_once():
    assert len(set(STAGE_ORDER)) == len(STAGE_ORDER) == 9
    assert STAGE_ORDER[0] == "query" and STAGE_ORDER[-1] == "assembly"


def test_a_request_carries_the_resolved_config_and_eval_only_switches_default_off():
    request = RetrievalRequest(
        tenant_id="t", allowed_classifications=ALL, question="q", top_k=5, config=BASELINE_DENSE
    )

    assert (request.capture, request.strict) == (False, False)


def test_a_candidate_key_is_doc_then_chunk():
    candidate = Candidate(chunk=_chunk(), dense_score=0.5, leg_ranks={"dense": 1}, leg_scores={})

    assert candidate.key == ("d", "d#00000") and candidate.fused_score is None


def test_to_public_belongs_to_slice_r():
    diagnostics = RetrievalDiagnostics(config_hash="h", total_ms=1.0, stages=())

    with pytest.raises(NotImplementedError, match="slice R"):
        diagnostics.to_public()


# ------------------------------------------------------------------------ repository surface

NEW_METHODS = (
    "search_lexical",
    "search_identifiers",
    "get_parent_blocks",
    "count_stale_analyzer",
    "list_document_ids",
)


def _shape(function):
    return [
        (p.name, p.kind, p.default)
        for p in inspect.signature(inspect.unwrap(function)).parameters.values()
        if p.name != "self"
    ]


@pytest.mark.parametrize("name", NEW_METHODS + ("upsert_document",))
@pytest.mark.parametrize("implementation", [InMemoryVectorRepository, PostgresVectorRepository])
def test_every_implementation_matches_the_abstract_signature(implementation, name):
    assert _shape(getattr(implementation, name)) == _shape(getattr(VectorRepository, name))


def test_the_new_methods_are_abstract():
    assert set(NEW_METHODS) <= VectorRepository.__abstractmethods__


def test_bm25_params_is_a_frozen_pair():
    params = Bm25Params(k1=0.9, b=0.4)

    assert (params.k1, params.b) == (0.9, 0.4)
    with pytest.raises(AttributeError):
        params.k1 = 1.0  # type: ignore[misc]


async def test_the_nul_guard_covers_terms_identifiers_and_the_new_arguments():
    repo = InMemoryVectorRepository()
    base = {
        "tenant_id": "t",
        "doc_id": "d",
        "chunk_id": "d#0",
        "text": "x",
        "embedding": (1.0,),
        "classification": Classification.PUBLIC,
        "embedding_model": "m",
    }
    bad_chunks = [
        ChunkRecord(**base, analyzer_version="a1-x", terms={"a\x00b": 1}, term_count=1),
        ChunkRecord(
            **base,
            analyzer_version="a1-x",
            terms={},
            term_count=0,
            identifiers=(IdentifierOccurrence("sku", "A\x001", 1),),
        ),
    ]
    for chunk in bad_chunks:
        with pytest.raises(UnstorableTextError):
            await repo.upsert_document("t", "d", [chunk], owner_user_id="u", source_name="s")
    with pytest.raises(UnstorableTextError):
        await repo.search_lexical(
            "t",
            [LexicalTerm("a\x00", ("a\x00",))],
            analyzer_version="a1-x",
            embedding_model="m",
            query_embedding=(1.0,),
            allowed_classifications=ALL,
            top_k=1,
            params=Bm25Params(0.9, 0.4),
        )
    with pytest.raises(UnstorableTextError):
        await repo.list_document_ids("t", after="a\x00")
    with pytest.raises(UnstorableTextError):
        await repo.get_parent_blocks("t", [("d", "p\x00")], allowed_classifications=ALL)
    assert await repo.count("t") == 0


async def test_the_lexical_searches_are_stubs_for_slice_l_in_memory():
    repo = InMemoryVectorRepository()

    with pytest.raises(NotImplementedError, match="slice L"):
        await repo.search_identifiers(
            "t",
            ["A1"],
            analyzer_version="a1-x",
            embedding_model="m",
            query_embedding=(1.0,),
            allowed_classifications=ALL,
            top_k=1,
        )


async def test_postgres_refuses_loudly_to_drop_lexical_data_until_phase_0b():
    # no database is touched: the refusal happens before any connection is used
    repo = PostgresVectorRepository(None)
    chunk = _chunk(analyzer_version="a1-x", terms={"a": 1}, term_count=1)

    with pytest.raises(NotImplementedError, match="phase 0b"):
        await repo.upsert_document("t", "d", [chunk], owner_user_id="u", source_name="s")
    with pytest.raises(NotImplementedError, match="phase 0b"):
        await repo.upsert_document(
            "t", "d", [_chunk()], owner_user_id="u", source_name="s", chunker_version="c1-x"
        )
    # an invalid upsert still fails validation first, with the ValueError the contract promises
    with pytest.raises(ValueError, match="term_count"):
        await repo.upsert_document(
            "t",
            "d",
            [_chunk(analyzer_version="a1-x", terms={"a": 1}, term_count=5)],
            owner_user_id="u",
            source_name="s",
        )
