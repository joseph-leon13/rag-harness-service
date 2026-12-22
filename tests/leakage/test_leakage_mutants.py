"""The mutant registries cannot hold a mutant that no test tries to detect."""

from typing import Any

from tests.leakage import (
    test_leakage_feedback_eval_paths as review_paths,
)
from tests.leakage import (
    test_leakage_invariance_answers as answers,
)
from tests.leakage import (
    test_leakage_invariance_conversations as conversations,
)
from tests.leakage import (
    test_leakage_invariance_pipeline as pipeline,
)
from tests.leakage import (
    test_leakage_invariance_postgres as postgres,
)
from tests.leakage.leakage_harness import DIMENSIONS, MUTANTS, SCENARIOS
from tests.leakage.leakage_state import STATE_MUTANTS

# registry -> the tests that prove its mutants are detected
DETECTORS: tuple[tuple[dict[str, Any], tuple[Any, ...]], ...] = (
    (MUTANTS, (pipeline.test_the_harness_detects_a_leak_introduced_by_each_mutant,)),
    (
        STATE_MUTANTS,
        (
            conversations.test_the_stale_thread_check_detects_a_removed_continuation_gate,
            conversations.test_the_conversation_observation_detects_a_widened_scope_on_each_verb,
            conversations.test_the_conversation_observation_detects_a_widened_re_retrieval,
            review_paths.test_the_review_observation_detects_a_removed_visibility_check,
            review_paths.test_the_review_and_eval_observations_detect_a_widened_scope,
        ),
    ),
    (postgres.PG_MUTANTS, (postgres.test_the_postgres_observation_detects_each_mutant,)),
)


def covered_mutants(test: Any) -> set[str]:
    """The mutant names a test is parametrized over."""
    names: set[str] = set()
    for mark in getattr(test, "pytestmark", []):
        if mark.name != "parametrize":
            continue
        argnames, values = mark.args[0], mark.args[1]
        if argnames == "mutant":
            names |= set(values)
        elif "mutant" in argnames:
            names |= {value[0] for value in values}
    return names


def undetected(registry: dict[str, Any], tests: tuple[Any, ...]) -> set[str]:
    return set(registry) - set().union(*(covered_mutants(test) for test in tests))


def test_every_registered_mutant_has_a_detecting_case():
    for registry, tests in DETECTORS:
        assert registry
        assert undetected(registry, tests) == set()
    answering = covered_mutants(
        answers.test_the_harness_detects_a_prompt_or_answer_leak_introduced_by_each_mutant
    )
    assert answering == {name for name, mutant in MUTANTS.items() if mutant.reaches_answers}


def test_every_mutant_names_real_dimensions_and_scenarios():
    scenarios = {scenario.name for scenario in SCENARIOS}
    for registry, _ in DETECTORS:
        for name, mutant in registry.items():
            assert mutant.dimensions and set(mutant.dimensions) <= set(DIMENSIONS), name
    assert {mutant.scenario for mutant in postgres.PG_MUTANTS.values()} <= scenarios
    assert {s for mutant in MUTANTS.values() for s in mutant.must_detect} <= scenarios


def test_the_registry_check_flags_a_mutant_nothing_detects():
    tests = DETECTORS[0][1]

    assert undetected({**MUTANTS, "a new mutant": None}, tests) == {"a new mutant"}
