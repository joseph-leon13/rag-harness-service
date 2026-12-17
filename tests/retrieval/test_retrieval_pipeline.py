"""The staged pipeline: one trace per stage, flags switch stages off, confidence stays the dense
cosine, the permission re-check, degraded legs, parent collapse, and the leg limit."""

import logging

import pytest

from rag_harness_service.core.exceptions import ConfigurationError
from rag_harness_service.core.flags import FlagName
from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import ChunkRecord
from rag_harness_service.retrieval.config import (
    BASELINE_DENSE,
    RetrievalConfig,
    resolve_retrieval_config,
)
from rag_harness_service.retrieval.contracts import STAGE_ORDER
from tests.authzhelpers import scope_allowing
from tests.fakes import make_settings
from tests.retrievalhelpers import EVERYTHING, build_env

DOCS = {
    "doc-reset": "Reset the gateway after error ERR-4031 by restarting the worker.",
    "doc-cache": "The cache evicts entries when memory pressure rises on the node.",
    "doc-upgrade": "Upgrade to v2.3.1 before enabling the new replica scheduler.",
}
CSV = (
    b"entity_id,notes,bin_location\n"
    b'E1333,"hex compressor, large",A-80-27\n'
    b'E1334,"flat washer second",B-11-02\n'
)
LEXICAL = RetrievalConfig(lexical=True)
FULL = RetrievalConfig(lexical=True, identifier=True)


async def seeded(**kwargs):
    env = build_env(**kwargs)
    for doc_id, text in DOCS.items():
        await env.ingest(doc_id, text)
    return env


def stages_of(outcome):
    return {trace.stage: trace for trace in outcome.diagnostics.stages}


# ---- one StageTrace per stage, skipped ones included ------------------------------------------


async def test_the_dense_default_leaves_one_trace_per_stage_in_order_with_the_rest_skipped():
    env = await seeded()

    outcome = await env.run("restart the gateway worker")

    assert tuple(trace.stage for trace in outcome.diagnostics.stages) == STAGE_ORDER
    skipped = {trace.stage for trace in outcome.diagnostics.stages if trace.skipped}
    assert skipped == {"lexical", "identifier", "fusion", "rerank", "diversity"}
    assert stages_of(outcome)["dense"].n_out == len(DOCS)
    assert stages_of(outcome)["assembly"].n_out == len(outcome.chunks)


async def test_a_full_hybrid_run_skips_only_what_has_nothing_to_do():
    env = await seeded()

    outcome = await env.run("ERR-4031 gateway", FULL)

    assert tuple(trace.stage for trace in outcome.diagnostics.stages) == STAGE_ORDER
    skipped = {trace.stage for trace in outcome.diagnostics.stages if trace.skipped}
    assert skipped == {"rerank", "diversity"}
    assert all(trace.duration_ms >= 0 for trace in outcome.diagnostics.stages)
    assert outcome.diagnostics.total_ms >= max(t.duration_ms for t in outcome.diagnostics.stages)


async def test_capture_mode_records_ordered_ids_per_stage_and_the_public_form_omits_them():
    env = await seeded()

    outcome = await env.run("restart the gateway worker", LEXICAL, capture=True)

    dense = stages_of(outcome)["dense"]
    assert dense.captured is not None and len(dense.captured) == len(DOCS)
    assert stages_of(outcome)["assembly"].captured == tuple(c["chunk_id"] for c in outcome.chunks)
    assert "captured" not in repr(outcome.diagnostics.to_public())
    assert (await env.run("restart the gateway worker")).diagnostics.stages[1].captured is None


# ---- each flag disables its stage ---------------------------------------------------------------


def _flags(**off: bool) -> dict[FlagName, bool]:
    names = {
        "lexical": FlagName.RETRIEVAL_LEXICAL,
        "identifier": FlagName.RETRIEVAL_IDENTIFIER,
        "diversity": FlagName.RETRIEVAL_DIVERSITY,
    }
    values = {name: True for name in names.values()}
    values.update({names[key]: enabled for key, enabled in off.items()})
    return values


SETTINGS_ALL_ON = make_settings(
    retrieval_lexical_enabled=True,
    retrieval_identifier_enabled=True,
    retrieval_near_duplicate_cosine=0.99,
    retrieval_max_chunks_per_doc=2,
)


@pytest.mark.parametrize(
    ("flag", "stage"),
    [("lexical", "lexical"), ("identifier", "identifier"), ("diversity", "diversity")],
)
async def test_each_runtime_flag_turns_its_stage_off(flag, stage):
    env = await seeded()
    on = resolve_retrieval_config(SETTINGS_ALL_ON, _flags())
    off = resolve_retrieval_config(SETTINGS_ALL_ON, _flags(**{flag: False}))

    ran = stages_of(await env.run("ERR-4031 gateway", on))
    switched = stages_of(await env.run("ERR-4031 gateway", off))

    assert not ran[stage].skipped
    assert switched[stage].skipped
    assert all(
        not switched[other].skipped == (not ran[other].skipped)
        for other in ("lexical", "identifier", "diversity")
        if other != stage
    )


def test_a_flag_can_only_turn_a_stage_off_never_on():
    quiet = make_settings(retrieval_lexical_enabled=False)  # the legs are off in settings
    assert resolve_retrieval_config(quiet, _flags()) == BASELINE_DENSE


# ---- confidence is the dense cosine -----------------------------------------------------------


async def test_a_lexical_only_run_reports_the_max_dense_cosine_as_confidence():
    env = await seeded()
    question = "restart the gateway worker"

    outcome = await env.run(question, RetrievalConfig(dense=False, lexical=True))

    assert outcome.chunks
    cosines = [env.cosine(question, DOCS[chunk["doc_id"]]) for chunk in outcome.chunks]
    assert outcome.confidence == pytest.approx(max(cosines))
    assert [chunk["score"] for chunk in outcome.chunks] == pytest.approx(cosines)
    assert all("fused_score" not in chunk for chunk in outcome.chunks)
    assert [trace.stage for trace in outcome.diagnostics.stages if trace.skipped] == [
        "dense",
        "identifier",
        "fusion",
        "rerank",
        "diversity",
    ]


async def test_a_hybrid_run_keeps_the_cosine_as_score_and_adds_the_fused_score():
    env = await seeded()
    question = "ERR-4031 gateway worker"

    outcome = await env.run(question, FULL)

    for chunk in outcome.chunks:
        assert chunk["score"] == pytest.approx(env.cosine(question, DOCS[chunk["doc_id"]]))
        assert chunk["fused_score"] > 0
        assert chunk["fused_score"] != chunk["score"]
    assert outcome.confidence == pytest.approx(max(c["score"] for c in outcome.chunks))
    reset = next(chunk for chunk in outcome.chunks if chunk["doc_id"] == "doc-reset")
    assert reset["legs"] == ["dense", "lexical", "identifier"]


async def test_no_chunks_means_zero_confidence_and_an_empty_trace():
    env = build_env()

    outcome = await env.run("anything at all")

    assert outcome.chunks == [] and outcome.confidence == 0.0
    assert stages_of(outcome)["assembly"].n_out == 0


# ---- the leg limit -----------------------------------------------------------------------------


@pytest.mark.parametrize(("candidate_k", "top_k", "expected"), [(50, 5, 50), (10, 30, 30)])
async def test_each_leg_is_asked_for_the_larger_of_candidate_k_and_top_k(
    candidate_k, top_k, expected
):
    env = await seeded()
    asked: list[int] = []
    original = env.vectors.search

    async def spy(*args, **kwargs):
        asked.append(kwargs["top_k"])
        return await original(*args, **kwargs)

    env.vectors.search = spy

    outcome = await env.run("gateway", RetrievalConfig(candidate_k=candidate_k), top_k=top_k)

    assert asked == [expected]
    assert len(outcome.chunks) == len(DOCS)  # assembly cuts to top_k, never the leg


# ---- the permission re-check -----------------------------------------------------------------


async def test_verify_drops_and_counts_a_forged_foreign_candidate(caplog):
    env = await seeded()
    original = env.vectors.search

    async def forging(tenant_id, query, **kwargs):
        hits = await original(tenant_id, query, **kwargs)
        template = hits[0]
        foreign = ChunkRecord(
            tenant_id="someone-else",
            doc_id="stolen",
            chunk_id="stolen#00000",
            text="foreign text",
            embedding=template.chunk.embedding,
            classification=Classification.INTERNAL,
            embedding_model=template.chunk.embedding_model,
        )
        above = ChunkRecord(
            tenant_id=tenant_id,
            doc_id="secret",
            chunk_id="secret#00000",
            text="secret text",
            embedding=template.chunk.embedding,
            classification=Classification.RESTRICTED,
            embedding_model=template.chunk.embedding_model,
        )
        forged = [type(template)(chunk=c, score=2.0, dense_score=2.0) for c in (foreign, above)]
        return forged + hits

    env.vectors.search = forging
    caplog.set_level(logging.ERROR)

    outcome = await env.run(
        "gateway restart", allowed=frozenset({Classification.PUBLIC, Classification.INTERNAL})
    )

    verify = stages_of(outcome)["verify"]
    assert verify.dropped == {"tenant": 1, "classification": 1}
    assert verify.n_in - verify.n_out == 2
    assert outcome.diagnostics.permission_violations == 2
    assert {chunk["doc_id"] for chunk in outcome.chunks} <= set(DOCS)
    assert any(r.levelno == logging.ERROR for r in caplog.records)
    assert "foreign text" not in caplog.text and "secret text" not in caplog.text


async def test_a_reader_never_gets_a_document_above_their_clearance_through_any_leg():
    env = await seeded()
    await env.ingest(
        "doc-hidden", "ERR-4031 gateway restart procedure", classification=Classification.RESTRICTED
    )

    outcome = await env.run(
        "ERR-4031 gateway restart",
        FULL,
        allowed=frozenset({Classification.PUBLIC, Classification.INTERNAL}),
    )

    assert "doc-hidden" not in {chunk["doc_id"] for chunk in outcome.chunks}
    assert outcome.diagnostics.permission_violations == 0


# ---- degraded and failing legs -------------------------------------------------------------------


def _break_lexical(env, error: Exception) -> None:
    async def boom(*args, **kwargs):
        raise error

    env.vectors.search_lexical = boom


async def test_a_failing_optional_leg_is_logged_recorded_and_the_dense_results_are_served(caplog):
    env = await seeded()
    baseline = await env.run("restart the gateway worker")
    _break_lexical(env, RuntimeError("secret detail"))
    caplog.set_level(logging.ERROR)

    outcome = await env.run("restart the gateway worker", LEXICAL)

    assert [c["chunk_id"] for c in outcome.chunks] == [c["chunk_id"] for c in baseline.chunks]
    assert outcome.diagnostics.degraded_legs == ("lexical",)
    assert stages_of(outcome)["lexical"].error == "RuntimeError"
    assert stages_of(outcome)["fusion"].skipped  # only one leg ran: nothing to fuse
    assert all("fused_score" not in c for c in outcome.chunks)
    errors = [r for r in caplog.records if r.levelno == logging.ERROR and r.exc_info]
    assert errors, "the failure must be logged at ERROR with its traceback"
    assert "restart the gateway" not in caplog.text  # never the question
    public = repr(outcome.diagnostics.to_public())
    assert "secret detail" not in public


async def test_strict_mode_raises_an_optional_leg_failure():
    env = await seeded()
    _break_lexical(env, RuntimeError("boom"))

    with pytest.raises(RuntimeError, match="boom"):
        await env.run("restart the gateway worker", LEXICAL, strict=True)


async def test_a_failing_leg_is_never_optional_when_dense_is_off():
    env = await seeded()
    _break_lexical(env, RuntimeError("boom"))

    with pytest.raises(RuntimeError, match="boom"):
        await env.run("restart the gateway worker", RetrievalConfig(dense=False, lexical=True))


async def test_a_failing_dense_leg_always_raises():
    env = await seeded()

    async def boom(*args, **kwargs):
        raise OSError("db down")

    env.vectors.search = boom

    with pytest.raises(OSError):
        await env.run("gateway", LEXICAL)


async def test_lexical_or_identifier_retrieval_without_a_profile_is_a_configuration_error():
    env = build_env(with_profile=False)

    with pytest.raises(ConfigurationError, match="profile"):
        await env.run("gateway", LEXICAL)
    with pytest.raises(ConfigurationError, match="profile"):
        await env.run("ERR-4031", RetrievalConfig(identifier=True))


async def test_identifier_retrieval_needs_a_profile_with_identifier_specs():
    from rag_harness_service.domain_profile.loader import load_profile
    from rag_harness_service.retrieval.deps import RetrievalDeps

    env = build_env()
    plain = load_profile("builtin:default", chunk_size=1000, chunk_overlap=100)
    deps = RetrievalDeps(
        settings=env.deps.settings,
        vectors=env.vectors,
        models=env.deps.models,
        breakers=env.deps.breakers,
        profile=plain,
    )
    from rag_harness_service.retrieval.pipeline import run_retrieval

    with pytest.raises(ConfigurationError, match="identifier"):
        await run_retrieval(deps, env.request("ERR-4031", RetrievalConfig(identifier=True)))


# ---- stale counts --------------------------------------------------------------------------------


async def test_the_stale_analyzer_count_runs_only_when_the_lexical_leg_ran_and_found_nothing():
    env = await seeded()
    calls: list[str] = []
    original = env.vectors.count_stale_analyzer

    async def spy(tenant_id, **kwargs):
        calls.append(tenant_id)
        return await original(tenant_id, **kwargs)

    env.vectors.count_stale_analyzer = spy

    await env.run("restart the gateway worker")  # lexical off
    await env.run("restart the gateway worker", LEXICAL)  # lexical finds rows
    assert calls == []

    outcome = await env.run("zzqq nonexistent wording", LEXICAL)  # lexical finds nothing
    assert calls == ["svc"]
    assert outcome.diagnostics.stale_analyzer_chunks == 0  # all chunks carry the current stamp


async def test_legacy_chunks_without_an_analyzer_stamp_are_counted_as_stale_for_lexical():
    env = build_env()
    text = "alpha beta gamma delta"
    await env.vectors.upsert_document(
        "svc",
        "legacy",
        [
            ChunkRecord(
                tenant_id="svc",
                doc_id="legacy",
                chunk_id="legacy#00000",
                text=text,
                embedding=tuple(env.embeddings._vec(text)),
                classification=Classification.INTERNAL,
                embedding_model=_identity(env),
            )
        ],
        owner_user_id="u",
        source_name="legacy.txt",
    )

    outcome = await env.run("alpha beta", LEXICAL)

    assert [c["doc_id"] for c in outcome.chunks] == ["legacy"]  # dense still serves it
    assert outcome.diagnostics.stale_analyzer_chunks == 1


def _identity(env) -> str:
    from rag_harness_service.gateway.embeddings import embedding_identity

    return embedding_identity(env.deps.settings.embedding_spec)


# ---- parent collapse --------------------------------------------------------------------------


async def test_sibling_table_rows_collapse_into_their_parent_block_once():
    env = build_env()
    await env.ingest("parts", CSV, filename="parts.csv")
    config = RetrievalConfig(dense=False, lexical=True)

    outcome = await env.run("compressor washer", config)

    assert len(outcome.chunks) == 1
    chunk = outcome.chunks[0]
    assert chunk["parent_id"] == "t000p000"
    assert "A-80-27" in chunk["text"] and "B-11-02" in chunk["text"]  # the whole parent block
    assert stages_of(outcome)["lexical"].n_out == 2  # two rows matched; one block stands for them


async def test_collapse_can_be_switched_off_and_non_table_chunks_are_untouched():
    env = build_env()
    await env.ingest("parts", CSV, filename="parts.csv")
    await env.ingest("note", "plain washer note")

    kept = await env.run(
        "compressor washer",
        RetrievalConfig(dense=False, lexical=True, collapse_parents=False),
    )
    collapsed = await env.run("compressor washer", RetrievalConfig(dense=False, lexical=True))

    assert sorted(c["chunk_id"] for c in kept.chunks) == [
        "note#00000",
        "parts#00000",
        "parts#00001",
    ]
    assert all("parent_id" not in c for c in collapsed.chunks if c["doc_id"] == "note")
    assert len([c for c in collapsed.chunks if c["doc_id"] == "parts"]) == 1


async def test_a_collapsed_parent_sits_at_the_best_rows_position_and_scores_its_cosine():
    env = build_env()
    await env.ingest("parts", CSV, filename="parts.csv")
    await env.ingest("note", "unrelated words appear here")
    question = "hex compressor large"

    outcome = await env.run(question)
    best_row = (
        await env.vectors.search(
            "svc",
            env.embeddings.embed_query(question),
            embedding_model=_identity(env),
            scope=scope_allowing("svc", EVERYTHING),
            top_k=1,
        )
    )[0]

    first = outcome.chunks[0]
    assert first["chunk_id"] == best_row.chunk.chunk_id == "parts#00000"
    assert first["score"] == best_row.dense_score
    assert "B-11-02" in first["text"]  # the sibling row's content rides in the parent block
    assert "parts#00001" not in [c["chunk_id"] for c in outcome.chunks]


# ---- redaction of collapsed parent blocks ------------------------------------------------------

PII_CSV = (
    b"entity_id,notes,bin_location\n"
    b'E1333,"hex compressor, large",A-80-27\n'
    b'E1334,"flat washer contact bob@example.com ssn 123-45-6789",B-11-02\n'
)
PII_MARKDOWN = (
    b"# Parts\n\n| part | bin |\n| --- | --- |\n| hex bolt | F-60-75 |\n"
    b"| flat nut bob@example.com 123-45-6789 | G-12-03 |\n"
)
RAW_PII = ("bob@example.com", "123-45-6789")


@pytest.mark.parametrize(
    ("filename", "content", "question"),
    [
        ("parts.csv", PII_CSV, "compressor washer"),
        ("parts.md", PII_MARKDOWN, "bolt nut"),
    ],
)
@pytest.mark.parametrize("config", [RetrievalConfig(dense=False, lexical=True), FULL])
async def test_a_collapsed_parent_block_is_redacted_like_any_other_chunk(
    filename, content, question, config
):
    env = build_env()
    await env.ingest("parts", content, filename=filename)

    outcome = await env.run(question, config)

    parents = [chunk for chunk in outcome.chunks if "parent_id" in chunk]
    assert len(parents) == 1, "the sibling rows must have collapsed into one parent block"
    text = parents[0]["text"]
    assert "<redacted:email>" in text and "<redacted:ssn>" in text
    assert not any(raw in text for raw in RAW_PII)
    assert not any(raw in chunk["text"] for chunk in outcome.chunks for raw in RAW_PII)


# ---- the dense score contract ------------------------------------------------------------------


def test_a_hit_without_its_dense_score_is_a_contract_error_naming_the_leg():
    from rag_harness_service.models.domain import SearchHit
    from rag_harness_service.retrieval.stages.legs import candidates_from_hits
    from tests.lexicalhelpers import indexed_chunk

    hit = SearchHit(chunk=indexed_chunk("t", "d", 0, "some secret words"), score=7.25)

    with pytest.raises(ValueError, match="lexical") as raised:
        candidates_from_hits("lexical", [hit])
    assert "secret" not in str(raised.value)


async def test_a_repository_that_drops_the_dense_score_degrades_the_optional_leg():
    from dataclasses import replace

    env = await seeded()
    original = env.vectors.search_lexical

    async def without_cosine(*args, **kwargs):
        return [replace(hit, dense_score=None) for hit in await original(*args, **kwargs)]

    env.vectors.search_lexical = without_cosine

    outcome = await env.run("restart the gateway worker", LEXICAL)

    assert outcome.diagnostics.degraded_legs == ("lexical",)
    assert stages_of(outcome)["lexical"].error == "ValueError"
    with pytest.raises(ValueError, match="dense_score"):
        await env.run("restart the gateway worker", LEXICAL, strict=True)
