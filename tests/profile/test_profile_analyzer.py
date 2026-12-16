"""Analyzer behavior: token rules, identifier spans, query terms."""

from pathlib import Path

import pytest

from rag_harness_service.domain_profile.loader import load_profile
from rag_harness_service.domain_profile.schema import IdentifierSpec
from rag_harness_service.models.domain import IdentifierOccurrence, LexicalTerm
from rag_harness_service.retrieval.lexical.analyzer import ProfileAnalyzer

FIXTURES = Path(__file__).parent.parent / "fixtures" / "profiles"
SIZES = {"chunk_size": 1000, "chunk_overlap": 100}


@pytest.fixture(scope="module")
def tech() -> ProfileAnalyzer:
    return ProfileAnalyzer.from_loaded(load_profile("tech_docs", **SIZES))


@pytest.fixture(scope="module")
def default() -> ProfileAnalyzer:
    return ProfileAnalyzer.from_loaded(load_profile("default", **SIZES))


def test_digit_bearing_tokens_are_never_stemmed_or_stopworded(default: ProfileAnalyzer) -> None:
    # the stemmer would turn "e1042s" into "e1042" if it ran on digit-bearing tokens
    assert default.tokens("304L v2 e1042s running") == ["304l", "v2", "e1042s", "run"]
    assert default.tokens("the a1 of") == ["a1"]


def test_stopwords_and_stemming_apply_to_plain_words(default: ProfileAnalyzer) -> None:
    assert default.tokens("The caches are running in the clusters") == [
        "cach",
        "run",
        "cluster",
    ]


def test_identifier_is_emitted_whole_and_as_unstemmed_subtokens(tech: ProfileAnalyzer) -> None:
    assert tech.tokens("see ERR-4031 now") == ["see", "err-4031", "err", "4031", "now"]
    assert tech.tokens("v2.3.1") == ["v2.3.1", "v2", "3", "1"]


def test_identifier_spans_are_leftmost_longest_and_non_overlapping(tech: ProfileAnalyzer) -> None:
    # error_code and ticket both match; the earlier-declared kind wins an exact tie.
    assert tech.identifiers("ABC-1234") == (IdentifierOccurrence("error_code", "ABC-1234", 1),)
    # the version pattern is longer than a bare hex or number from the same start.
    assert tech.identifiers("v1.0.0-rc.1") == (IdentifierOccurrence("version", "v1.0.0-rc.1", 1),)
    counts = tech.identifiers("E1042 and E1042, then 0xDEADBEEF")
    assert counts == (
        IdentifierOccurrence("error_code", "E1042", 2),
        IdentifierOccurrence("hex", "0xdeadbeef", 1),
    )
    assert tech.query_identifiers("E1042 e1042 0X1F") == ("E1042",)


def test_tokens_are_deterministic_and_surrogates_are_dropped(default: ProfileAnalyzer) -> None:
    text = "alpha \ud800beta\udfff gamma 304L"
    first = default.tokens(text)
    assert first == default.tokens(text)
    assert all(not any("\ud800" <= char <= "\udfff" for char in token) for token in first)
    assert "alpha" in first and "gamma" in first


def test_surrogate_inside_identifier_token_is_dropped() -> None:
    # A permissive identifier pattern can capture a lone surrogate (category Cs), which `\w+` never
    # matches: the whole token must be refused while its clean sub-token survives.
    loaded = load_profile(str(FIXTURES / "valid_tech.yaml"), **SIZES)
    permissive = IdentifierSpec(kind="blob", pattern=r"\S+", case="preserve", examples=["abc"])
    analyzer = ProfileAnalyzer(loaded.profile.model_copy(update={"identifiers": [permissive]}))
    tokens = analyzer.tokens("x \ud800ab y")
    assert "\ud800ab" not in tokens
    assert not any("\ud800" <= char <= "\udfff" for token in tokens for char in token)
    assert tokens == ["x", "ab", "y"]
    assert analyzer.tokens("x \ud800 y") == ["x", "y"]  # a bare surrogate yields nothing at all


def test_single_subtoken_identifier_is_emitted_once(tech: ProfileAnalyzer) -> None:
    assert tech.tokens("E1042") == ["e1042"]
    assert tech.tokens("SKU-304") == ["sku-304", "sku", "304"]
    assert tech.term_frequencies("E1042") == ({"e1042": 1}, 1)


def test_token_length_bounds(default: ProfileAnalyzer) -> None:
    assert "x" * 65 not in default.tokens("x" * 65)
    assert default.tokens("x" * 64) == ["x" * 64]


def test_char_map_and_unicode_normalization() -> None:
    loaded = load("valid_min")
    mapped = ProfileAnalyzer(
        loaded.profile.model_copy(
            update={"analyzer": loaded.profile.analyzer.model_copy(update={"char_map": {"_": " "}})}
        )
    )
    assert mapped.tokens("snake_case ＡＢ") == ["snake", "case", "ab"]


def test_term_frequencies_count_tokens(default: ProfileAnalyzer) -> None:
    frequencies, length = default.term_frequencies("cache cache 304L")
    assert frequencies == {"cach": 2, "304l": 1}
    assert length == 3


def test_query_terms_expand_synonym_groups_and_dedupe() -> None:
    analyzer = ProfileAnalyzer.from_loaded(load("valid_tech"))
    terms = analyzer.query_terms("Colour and color vehicle bus")
    assert terms == (
        LexicalTerm(key="color", members=("color", "colour")),
        LexicalTerm(key="automobil", members=("automobil", "car", "vehicl")),
        LexicalTerm(key="bus", members=("bus",)),
    )
    assert analyzer.query_terms("") == ()


def load(name: str):
    return load_profile(str(FIXTURES / f"{name}.yaml"), **SIZES)
