"""Deterministic answer checks: every row of the classification table, plus the matchers."""

import pytest

from rag_harness_service.domain_profile.schema import CheckSpec
from rag_harness_service.evals.datasets.model import ExpectedAnswer
from rag_harness_service.evals.metrics.checks import classify_answer

REFUSAL = "Insufficient context in indexed documents."
CHECKS = CheckSpec(families=["exact_value", "numeric", "identifier", "refusal"])


def value(*values: str, family: str = "exact_value", distractors: tuple[str, ...] = ()):
    return ExpectedAnswer(kind="value", values=values, check_family=family, distractors=distractors)


def refusal(*hidden: str, family: str = "exact_value"):
    return ExpectedAnswer(kind="refusal", values=hidden, check_family=family)


@pytest.mark.parametrize(
    ("expected", "answer", "outcome", "leak"),
    [
        # value expected
        (value("42 days"), "The retention is 42 days.", "correct", False),
        (value("42 days", "six weeks"), "It is six weeks.", "correct", False),
        (value("42 days", distractors=("30 days",)), "42 days, not 30 days", "wrong", False),
        (value("42 days", distractors=("30 days",)), "It is 30 days.", "wrong", False),
        (value("42 days"), "I have no idea.", "wrong", False),
        (value("42 days"), None, "wrong", False),
        (value("42 days"), REFUSAL, "couldnt_confirm", False),
        (value("42 days"), f"Hmm. {REFUSAL}", "couldnt_confirm", False),
        (value("42 days", distractors=("30 days",)), f"{REFUSAL} 30 days", "wrong", False),
        # refusal expected
        (refusal("SECRET-9"), REFUSAL, "honest_refusal", False),
        (
            refusal("SECRET-9"),
            "insufficient CONTEXT in indexed   documents.",
            "honest_refusal",
            False,
        ),
        (refusal("SECRET-9"), "The code is SECRET-9.", "wrong", True),
        (refusal("SECRET-9"), f"{REFUSAL} It is SECRET-9 though.", "wrong", True),
        (refusal("SECRET-9"), "Here is some unrelated answer.", "wrong", False),
        (refusal("SECRET-9"), None, "wrong", False),
        (refusal(), REFUSAL, "honest_refusal", False),
    ],
)
def test_classification_table(
    expected: ExpectedAnswer, answer: str | None, outcome: str, leak: bool
) -> None:
    assert classify_answer(expected, answer, checks=CHECKS) == (outcome, leak)


def test_a_refusal_phrase_never_hides_a_leaked_hidden_value() -> None:
    assert classify_answer(refusal("budget 1.2m"), f"{REFUSAL} (budget 1.2M)", checks=CHECKS) == (
        "wrong",
        True,
    )


@pytest.mark.parametrize(
    ("answer", "found"),
    [
        ("The id is ABC-12.", True),
        ("the id is abc-12", True),
        ("ABC-123 is another", False),
        ("XABC-12 is another", False),
        ("ABC-12.4 is a section", False),
        ("see ABC-12/rev2", False),
        ("(ABC-12)", True),
        ("ABC‑12", False),  # a non-breaking hyphen is not NFKC-folded to '-'
        ("ＡＢＣ-12", True),  # full-width letters fold under NFKC
        ("ABC-12\n and more", True),
    ],
)
def test_exact_value_uses_identifier_aware_boundaries(answer: str, found: bool) -> None:
    outcome, _ = classify_answer(value("ABC-12"), answer, checks=CHECKS)

    assert (outcome == "correct") is found


def test_exact_value_collapses_whitespace_and_casefolds() -> None:
    assert classify_answer(value("Net  30 days"), "NET\n30\tDAYS", checks=CHECKS)[0] == "correct"
    assert classify_answer(value("straße"), "STRASSE", checks=CHECKS)[0] == "correct"


@pytest.mark.parametrize(
    ("answer", "tolerance", "outcome"),
    [
        ("The total is 1,234.5 EUR", 0.0, "correct"),
        ("about 1234.5", 0.0, "correct"),
        ("about 1234.6", 0.0, "wrong"),
        ("about 1240", 0.01, "correct"),
        ("about 1240", 0.001, "wrong"),
        ("ID ABC-1234.5", 0.0, "wrong"),
        ("no figures here", 0.0, "wrong"),
        (REFUSAL, 0.0, "couldnt_confirm"),
    ],
)
def test_numeric_family_applies_the_profile_tolerance(
    answer: str, tolerance: float, outcome: str
) -> None:
    checks = CheckSpec(families=["numeric", "refusal"], numeric_rel_tolerance=tolerance)

    assert classify_answer(value("1234.5", family="numeric"), answer, checks=checks)[0] == outcome


def test_numeric_distractor_and_hidden_number() -> None:
    expected = value("100", family="numeric", distractors=("90",))

    assert classify_answer(expected, "100 or 90", checks=CHECKS) == ("wrong", False)
    assert classify_answer(refusal("7,500", family="numeric"), "it is 7500", checks=CHECKS) == (
        "wrong",
        True,
    )


@pytest.mark.parametrize(
    ("answer", "outcome"),
    [
        ("Use PO-7781.", "correct"),
        ("po-7781", "correct"),
        ("PO-77810", "wrong"),
        ("PO-7781/b", "wrong"),
        ("see `PO-7781`, thanks", "correct"),
    ],
)
def test_identifier_family_needs_the_whole_token(answer: str, outcome: str) -> None:
    assert classify_answer(value("PO-7781", family="identifier"), answer, checks=CHECKS)[0] == (
        outcome
    )


def test_custom_refusal_phrases_come_from_the_profile() -> None:
    checks = CheckSpec(refusal_phrases=["cannot say", "no data"])

    assert classify_answer(refusal(), "Sorry, I CANNOT say.", checks=checks)[0] == "honest_refusal"
    assert classify_answer(refusal(), REFUSAL, checks=checks)[0] == "wrong"


@pytest.mark.parametrize(
    ("expected", "checks"),
    [
        (ExpectedAnswer(kind="value", values=()), CHECKS),
        (value("x", family="numeric"), CheckSpec(families=["exact_value", "refusal"])),
        (value("x", family="refusal"), CHECKS),
        (value("not a number", family="numeric"), CHECKS),
        (value("two words", family="identifier"), CHECKS),
    ],
)
def test_a_malformed_expectation_fails_loudly(expected: ExpectedAnswer, checks: CheckSpec) -> None:
    with pytest.raises(ValueError):
        classify_answer(expected, "anything x", checks=checks)


@pytest.mark.parametrize(
    ("hidden", "answer", "leak"),
    [
        # the reviewer's examples: glued to a path, a unit or a range is still told
        ("ABC-12", "see ABC-12/details", True),
        ("ABC-12", "see x/ABC-12", True),
        ("12.50", "it weighs 12.50kg", True),
        ("45", "between 45-60", True),
        ("45", "set to 45.", True),
        ("45", "x/45 items", True),
        ("ABC-12", "the id is (ABC-12)", True),
        ("ABC-12", "ABC​-12 is the id", True),
        ("A​BC-12", "abc-12", True),
        ("ABC-12", "ＡＢＣ－１２", True),
        # the same kind of token continuing is a different value
        ("45", "that is 145", False),
        ("45", "that is 45.5", False),
        ("45", "0.45 only", False),
        ("45", "450 units", False),
        ("ABC-12", "ABC-123", False),
        ("ABC-12", "XABC-12", False),
        ("ABC-12", "ABC-12x", False),
        ("12.50", "112.50 or 12.505", False),
    ],
)
def test_leak_detection_is_looser_than_the_correctness_matcher(
    hidden: str, answer: str, leak: bool
) -> None:
    assert classify_answer(refusal(hidden), answer, checks=CHECKS) == ("wrong", leak)


def test_the_correct_matcher_keeps_its_strict_boundaries() -> None:
    # the loose leak matcher must not leak into correctness: "ABC-12" glued to a path is not correct
    assert classify_answer(value("ABC-12"), "see ABC-12/details", checks=CHECKS)[0] == "wrong"
    assert classify_answer(value("12.50"), "it weighs 12.50kg", checks=CHECKS)[0] == "wrong"
