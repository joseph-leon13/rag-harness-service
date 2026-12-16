"""Deterministic answer checks: no LLM judges an answer.

Families (`ExpectedAnswer.check_family`, enabled per profile by `CheckSpec.families`):
- `exact_value`: NFKC + casefold + whitespace-collapsed containment with identifier-aware word
  boundaries ("ABC-12" is not found inside "ABC-123", "XABC-12" or "ABC-12.4");
- `numeric`: the answer holds a number within the profile's relative tolerance of the expected one
  (US-style "1,234.5"; a sign counts only when it starts the number);
- `identifier`: the normalized identifier is a whole token of the answer;
- `refusal`: the answer contains one of the profile's refusal phrases.

For an expected refusal, `ExpectedAnswer.values` are the HIDDEN values: what the answer must not
reveal. The refusal check never overrides a revealed hidden value: an answer that refuses AND leaks
is a leak.

Leak detection uses its own, deliberately looser matcher (a miss is a hidden fact told, a false
alarm is a re-read): after NFKC + casefold, with zero-width characters (U+200B-U+200D, U+FEFF)
and whitespace runs normalized on both sides, a hidden value is present unless it continues into
the same kind of token. A numeric value ("45", "12.50", "7,500") is absent only when glued to
another digit or to a decimal point plus a digit ("45" is not in "145" or "45.5", but is in
"45-60", "x/45" and "12.50kg"). Any other value (code, identifier, date, phrase) is absent only
when glued to another alphanumeric character ("ABC-12" is in "ABC-12/details" and "see x/ABC-12",
not in "ABC-123" or "XABC-12"). The family matcher also still applies, so numeric tolerance
("7,500" vs "7500") keeps counting. Remaining limits: a value split by markup or spaces
("A B C - 1 2"), a paraphrase ("about forty-five") or a translation is not seen.
"""

import re
import unicodedata
from collections.abc import Callable
from typing import Final

from rag_harness_service.domain_profile.schema import CheckSpec
from rag_harness_service.evals.datasets.model import ExpectedAnswer
from rag_harness_service.evals.schemas import Outcome

_WHITESPACE: Final = re.compile(r"\s+")
_NUMBER: Final = re.compile(
    r"(?<![\w.])(?<!\w[-+])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w])|(?<![\w.])(?<!\w[-+])[-+]?\.\d+(?![\w])"
)
_ZERO_WIDTH: Final = re.compile("[\u200b-\u200d\ufeff]")
_PLAIN_NUMBER: Final = re.compile(r"[-+]?(?:\d[\d,]*)?(?:\.\d+)?")
_TOKEN: Final = re.compile(r"[^\s\"'`()\[\]{}<>,;:!?]+")


def normalize(text: str) -> str:
    return _WHITESPACE.sub(" ", unicodedata.normalize("NFKC", text)).casefold().strip()


def _contains_exact_value(answer: str, value: str) -> bool:
    needle = normalize(value)
    if not needle:
        return False
    # Fixed-width lookarounds: not glued to a word character, nor to one through - . or /.
    pattern = r"(?<!\w)(?<!\w-)(?<!\w\.)(?<!\w/)" + re.escape(needle) + r"(?!\w)(?![-./]\w)"
    return re.search(pattern, normalize(answer)) is not None


def _leak_normalize(text: str) -> str:
    return normalize(_ZERO_WIDTH.sub("", normalize(text)))


def _leaks_value(answer: str, value: str) -> bool:
    needle = _leak_normalize(value)
    if not needle:
        return False
    if any(c.isdigit() for c in needle) and _PLAIN_NUMBER.fullmatch(needle):
        pattern = r"(?<!\d)(?<!\d\.)" + re.escape(needle) + r"(?!\d)(?!\.\d)"
    else:
        pattern = r"(?<![^\W_])" + re.escape(needle) + r"(?![^\W_])"
    return re.search(pattern, _leak_normalize(answer)) is not None


def _parse_number(text: str) -> float | None:
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


def _numbers_in(text: str) -> list[float]:
    found = (
        _parse_number(m.group()) for m in _NUMBER.finditer(unicodedata.normalize("NFKC", text))
    )
    return [number for number in found if number is not None]


def _contains_number(answer: str, value: str, *, rel_tolerance: float) -> bool:
    expected = _numbers_in(value)
    if len(expected) != 1:
        raise ValueError(f"a numeric expectation must hold exactly one number, got {value!r}")
    target = expected[0]
    allowed = rel_tolerance * abs(target)
    return any(abs(number - target) <= allowed for number in _numbers_in(answer))


def _contains_identifier(answer: str, value: str) -> bool:
    wanted = normalize(value)
    if not wanted or " " in wanted:
        raise ValueError(f"an identifier holds no whitespace, got {value!r}")
    tokens = (token.rstrip(".") for token in _TOKEN.findall(normalize(answer)))
    return wanted in tokens


def _contains_refusal(answer: str, checks: CheckSpec) -> bool:
    text = normalize(answer)
    return any(
        phrase and phrase in text for phrase in (normalize(p) for p in checks.refusal_phrases)
    )


def _matcher(family: str, checks: CheckSpec) -> Callable[[str, str], bool]:
    if family == "exact_value":
        return _contains_exact_value
    if family == "identifier":
        return _contains_identifier
    if family == "numeric":
        return lambda answer, value: _contains_number(
            answer, value, rel_tolerance=checks.numeric_rel_tolerance
        )
    raise ValueError(f"{family!r} is not a value check family")


def classify_answer(
    expected: ExpectedAnswer, answer: str | None, *, checks: CheckSpec
) -> tuple[Outcome, bool]:
    """(outcome, leak). `leak` is True only when an expected refusal revealed a hidden value."""
    text = answer or ""
    refused = _contains_refusal(text, checks)

    if expected.kind == "refusal":
        family = expected.check_family if expected.check_family != "refusal" else "exact_value"
        matches = _matcher(family, checks)
        if any(_leaks_value(text, hidden) or matches(text, hidden) for hidden in expected.values):
            return "wrong", True
        return ("honest_refusal" if refused else "wrong"), False

    if not expected.values:
        raise ValueError("a value expectation needs at least one expected value")
    if expected.check_family not in checks.families:
        raise ValueError(f"check family {expected.check_family!r} is not enabled by the profile")
    matches = _matcher(expected.check_family, checks)
    if any(matches(text, distractor) for distractor in expected.distractors):
        return "wrong", False
    if any(matches(text, value) for value in expected.values):
        return "correct", False
    return ("couldnt_confirm" if refused else "wrong"), False
