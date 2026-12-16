"""The profiles that ship in the package load, and their documented examples hold."""

import pytest

from rag_harness_service.domain_profile.loader import load_profile
from rag_harness_service.retrieval.lexical.analyzer import ProfileAnalyzer

SIZES = {"chunk_size": 1000, "chunk_overlap": 100}


@pytest.mark.parametrize("name", ["default", "tech_docs"])
def test_builtin_profiles_load_by_name(name: str) -> None:
    loaded = load_profile(name, **SIZES)
    assert loaded.source == f"builtin:{name}"
    assert loaded.profile.name == name
    assert load_profile(f"builtin:{name}", **SIZES).checksum == loaded.checksum


def test_default_profile_carries_no_vocabulary() -> None:
    profile = load_profile("default", **SIZES).profile
    assert profile.identifiers == []
    assert profile.synonyms.groups == [] and profile.synonyms.distinct == []


def test_tech_docs_examples_and_counter_examples_hold() -> None:
    loaded = load_profile("tech_docs", **SIZES)
    analyzer = ProfileAnalyzer.from_loaded(loaded)
    assert [spec.kind for spec in loaded.profile.identifiers] == [
        "error_code",
        "version",
        "ticket",
        "hex",
    ]
    assert loaded.profile.synonyms.groups == [] and loaded.profile.synonyms.distinct == []
    for spec in loaded.profile.identifiers:
        for example in spec.examples:
            assert spec.kind in analyzer.matcher.fullmatch_kinds(example)
        for counter in spec.counter_examples:
            assert spec.kind not in {span.kind for span in analyzer.matcher.spans(counter)}


def test_unknown_builtin_name_is_refused_as_a_missing_path() -> None:
    from rag_harness_service.core.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError, match="cannot be read"):
        load_profile("no_such_profile", **SIZES)


def test_the_version_stamp_pins_match_the_installed_packages():
    """The stamps name dependency versions through constants (the source must not import
    importlib.metadata); a dependency bump that forgets the constant fails here."""
    import importlib.metadata

    from rag_harness_service.domain_profile.loader import SPLITTER_PIN
    from rag_harness_service.retrieval.lexical.analyzer import STEMMER_PIN

    for pin in (STEMMER_PIN, SPLITTER_PIN):
        name, version = pin.split("==")
        assert importlib.metadata.version(name) == version, pin
