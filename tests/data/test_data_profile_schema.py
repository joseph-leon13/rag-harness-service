"""DomainProfile schema (Phase 0a): strict, frozen, bounded. Loader guards belong to slice P."""

import inspect

import pytest
from pydantic import ValidationError

from rag_harness_service.domain_profile import loader
from rag_harness_service.domain_profile.schema import (
    AnalyzerSpec,
    ChunkingSpec,
    DomainProfile,
    IdentifierSpec,
    LoadedProfile,
    SynonymSpec,
)

MINIMAL = {"schema_version": 1, "name": "minimal", "version": 1, "description": "d"}


def profile(**overrides) -> DomainProfile:
    return DomainProfile.model_validate({**MINIMAL, **overrides})


def test_a_minimal_profile_gets_the_documented_defaults():
    p = profile()

    assert p.analyzer == AnalyzerSpec(
        unicode_form="NFKC",
        stopwords="english_minimal",
        stemmer="english",
        min_token_chars=1,
        max_token_chars=64,
        char_map={},
    )
    assert p.identifiers == [] and p.synonyms == SynonymSpec()
    assert p.chunking.strategy == "recursive"
    assert (p.chunking.chunk_size, p.chunking.chunk_overlap) == (None, None)
    assert p.checks.families == ["exact_value", "refusal"]
    assert p.checks.refusal_phrases == ["Insufficient context in indexed documents."]


def test_the_profile_is_frozen_and_rejects_unknown_keys_at_every_level():
    p = profile()
    with pytest.raises(ValidationError):
        p.name = "other"
    with pytest.raises(ValidationError):
        profile(surprise=1)
    with pytest.raises(ValidationError):
        profile(analyzer={"stemmer": "english", "surprise": 1})
    with pytest.raises(ValidationError):
        profile(chunking={"table": {"surprise": 1}})


@pytest.mark.parametrize(
    "overrides",
    [
        {"schema_version": 2},
        {"name": "Has-Caps"},
        {"name": "1starts_with_digit"},
        {"name": "x" * 33},
        {"version": 0},
        {"description": "x" * 501},
        {"analyzer": {"stemmer": "porter"}},
        {"analyzer": {"unicode_form": "NFD"}},
        {"analyzer": {"min_token_chars": 0}},
        {"analyzer": {"max_token_chars": 7}},
        {"analyzer": {"char_map": {"ab": "x"}}},
        {"analyzer": {"char_map": {"": "x"}}},
        {"analyzer": {"char_map": {"a": "12345"}}},
        {"chunking": {"strategy": "semantic"}},
        {"chunking": {"chunk_size": 99}},
        {"chunking": {"chunk_size": 500, "chunk_overlap": 500}},
        {"chunking": {"table": {"rows_per_chunk": 0}}},
        {"chunking": {"table": {"formats": ["xlsx"]}}},
        {"checks": {"families": ["fuzzy"]}},
        {"checks": {"numeric_rel_tolerance": 0.5}},
        {"synonyms": {"distinct": [["only-one"]]}},
        {"identifiers": [{"kind": "Bad Kind", "pattern": "x", "examples": ["x"]}]},
        {"identifiers": [{"kind": "sku", "pattern": "", "examples": ["x"]}]},
        {"identifiers": [{"kind": "sku", "pattern": "x" * 201, "examples": ["x"]}]},
        {"identifiers": [{"kind": "sku", "pattern": "x", "examples": []}]},
        {"identifiers": [{"kind": "sku", "pattern": "x", "examples": ["x"], "case": "title"}]},
        {"identifiers": [{"kind": f"k{i}", "pattern": "x", "examples": ["x"]} for i in range(33)]},
    ],
)
def test_out_of_contract_profiles_are_refused(overrides):
    with pytest.raises(ValidationError):
        profile(**overrides)


def test_a_char_map_that_deletes_a_character_is_schema_valid_the_loader_judges_merges():
    # `L` -> `` is exactly the shape the loader's analyzer-merge guard (slice P) must catch
    assert profile(analyzer={"char_map": {"L": ""}}).analyzer.char_map == {"L": ""}


def test_a_full_identifier_spec_round_trips_through_json():
    p = profile(
        identifiers=[
            {
                "kind": "sku",
                "pattern": r"SKU-\d+L?",
                "case": "preserve",
                "examples": ["SKU-304", "SKU-304L"],
                "counter_examples": ["SKU-"],
            }
        ],
        synonyms={"groups": [["alpha", "beta"]], "distinct": [["alpha", "gamma"]]},
    )

    assert DomainProfile.model_validate(p.model_dump(mode="json")) == p
    assert isinstance(p.identifiers[0], IdentifierSpec)
    assert p.synonyms.distinct == [("alpha", "gamma")]


def test_chunking_overlap_alone_is_resolved_later_against_the_setting():
    # only one of the pair set: the loader compares it with the other's SETTING value
    assert ChunkingSpec(chunk_overlap=50).chunk_size is None


def test_the_loader_signature_is_frozen_and_unimplemented_until_slice_p():
    signature = inspect.signature(loader.load_profile)

    assert list(signature.parameters) == ["ref", "chunk_size", "chunk_overlap"]
    assert signature.parameters["chunk_size"].kind is inspect.Parameter.KEYWORD_ONLY
    assert signature.parameters["chunk_overlap"].kind is inspect.Parameter.KEYWORD_ONLY
    assert signature.return_annotation is LoadedProfile
    with pytest.raises(NotImplementedError, match="slice P"):
        loader.load_profile("default", chunk_size=1000, chunk_overlap=150)
