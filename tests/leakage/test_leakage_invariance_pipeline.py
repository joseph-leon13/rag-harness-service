"""Twin-world invariance of the retrieval pipeline: for the same caller, the pipeline's output must
not depend on documents the caller may not read (a higher classification, another tenant).

Runs with every leg on, with the shipped default (lexical on, identifier off) and dense-only.
Also proves the harness can see a leak: each registered mutant must make the twin worlds differ."""

import pytest

from rag_harness_service.core.config import Settings
from tests.harness.conftest import stack_factory  # noqa: F401
from tests.leakage.leakage_harness import (
    DIMENSIONS,
    MUTANT_CASES,
    MUTANTS,
    SCENARIOS,
    build_twins,
    differences,
    observe_pipeline,
)

LEGS = pytest.mark.parametrize(
    ("lexical", "identifier"),
    [(True, True), (True, False), (False, False)],
    ids=["every-leg", "shipped-default", "dense-only"],
)
DIMENSION = pytest.mark.parametrize("dimension", list(DIMENSIONS.values()), ids=list(DIMENSIONS))
SCENARIO = pytest.mark.parametrize("scenario", SCENARIOS, ids=[s.name for s in SCENARIOS])


@DIMENSION
@SCENARIO
@LEGS
async def test_the_pipeline_output_is_identical_with_and_without_hidden_documents(
    stack_factory,  # noqa: F811
    dimension,
    scenario,
    lexical,
    identifier,
):
    twins = await build_twins(
        stack_factory, dimension, scenario, lexical=lexical, identifier=identifier
    )

    for question in scenario.questions:
        visible = await observe_pipeline(twins.visible, question)
        hidden = await observe_pipeline(twins.hidden, question)

        # positive control: the visible documents are retrievable, so equality is not vacuous
        assert visible["chunks"], f"no visible chunk for {question!r}"
        assert ("lexical" in visible["legs"], "identifier" in visible["legs"]) == (
            lexical,
            identifier,
        )
        assert visible["retrieve_only"], f"retrieve_only found nothing for {question!r}"
        visible_ids = {d.doc_id for d in (*scenario.visible, *scenario.visible_raw)}
        assert {c["doc_id"] for c in hidden["chunks"]} <= visible_ids
        assert differences(visible, hidden) == []


def test_the_shipped_default_configuration_is_the_one_exercised():
    assert Settings.model_fields["retrieval_lexical_enabled"].default is True
    assert Settings.model_fields["retrieval_identifier_enabled"].default is False


@DIMENSION
async def test_the_hybrid_world_really_runs_the_lexical_and_identifier_legs(
    stack_factory,  # noqa: F811
    dimension,
):
    # guards the harness itself: a hybrid run that silently degraded to dense would prove little
    scenario = next(s for s in SCENARIOS if s.name == "identifier_only_in_hidden")
    twins = await build_twins(stack_factory, dimension, scenario, lexical=True)

    observed = await observe_pipeline(twins.hidden, "what does ERR-2001 mean")

    stages = {stage["stage"]: stage for stage in observed["stages"]}
    for leg in ("lexical", "identifier"):
        assert stages[leg]["skipped"] is False and stages[leg]["error"] is None
    assert observed["legs"]["identifier"]["doc_ids"] == ["v-code"]
    assert observed["degraded_legs"] == []
    assert observed["chunks"]


@DIMENSION
async def test_the_stale_and_parent_scenario_has_visible_positive_controls(
    stack_factory,  # noqa: F811
    dimension,
):
    # without visible stale documents and a visible parent block the equality above could hold
    # only because the counters and the parent read were never exercised
    scenario = next(s for s in SCENARIOS if s.name == "stale_and_parented_hidden_documents")
    twins = await build_twins(stack_factory, dimension, scenario, lexical=True)

    observed = await observe_pipeline(twins.hidden, scenario.questions[0])

    reads = observed["legs"]["repository_reads"]
    assert reads["stale_embedding_chunks"] == 1
    assert reads["stale_analyzer_chunks"] == 1
    assert list(reads["parent_blocks"]) == ["rv-parented/p1"]


# ------------------------------------------------------------------------------ mutant registry


@pytest.mark.parametrize(("mutant", "dimension_name"), MUTANT_CASES)
async def test_the_harness_detects_a_leak_introduced_by_each_mutant(
    stack_factory,  # noqa: F811
    monkeypatch,
    mutant,
    dimension_name,
):
    dimension = DIMENSIONS[dimension_name]
    detected: list[str] = []
    with MUTANTS[mutant].install(monkeypatch):
        for scenario in SCENARIOS:
            twins = await build_twins(stack_factory, dimension, scenario, lexical=True)
            for question in scenario.questions:
                visible = await observe_pipeline(twins.visible, question)
                hidden = await observe_pipeline(twins.hidden, question)
                if differences(visible, hidden):
                    detected.append(scenario.name)

    assert detected, f"mutant {mutant!r} went unnoticed on dimension {dimension.name!r}"
    for name in MUTANTS[mutant].must_detect:
        assert name in detected, f"mutant {mutant!r} escaped scenario {name!r}"
