"""Profile loader: refusals, checksum, version stamps."""

from pathlib import Path

import pytest

from rag_harness_service.core.exceptions import ConfigurationError
from rag_harness_service.domain_profile.loader import MAX_PROFILE_BYTES, load_profile

FIXTURES = Path(__file__).parent.parent / "fixtures" / "profiles"
SIZES = {"chunk_size": 1000, "chunk_overlap": 100}


def load(name: str):
    return load_profile(str(FIXTURES / f"{name}.yaml"), **SIZES)


def write_profile(tmp_path: Path, text: str) -> str:
    path = tmp_path / "profile.yaml"
    path.write_text(text, encoding="utf-8")
    return str(path)


@pytest.mark.parametrize(
    ("fixture", "message"),
    [
        ("bad_direct_merge", "merged by the synonym groups (colour -> color)"),
        ("bad_transitive_merge", "alpha -> beta -> gamma -> delta"),
        ("bad_analyzer_merge", "the analyzer merges '304L' and '304' into '304'"),
        ("bad_identifier_merge", "normalize to the same code identifier 'E1042'"),
        ("bad_duplicate_key", "duplicate key 'version'"),
        ("bad_regex_empty_match", "pattern matches the empty string"),
        ("bad_multiword_synonym", "'hot dog' must analyze to exactly one token"),
    ],
)
def test_each_bad_fixture_is_refused_with_its_message(fixture: str, message: str) -> None:
    with pytest.raises(ConfigurationError) as excinfo:
        load(fixture)
    assert message in excinfo.value.message


def test_valid_fixtures_load_and_close_synonym_groups() -> None:
    assert load("valid_min").synonym_groups == {}
    tech = load("valid_tech")
    assert tech.synonym_groups["car"] == ("automobil", "car", "vehicl")
    assert tech.synonym_groups["color"] == ("color", "colour")
    assert "bus" not in tech.synonym_groups


def test_duplicate_yaml_key_is_refused_not_last_wins(tmp_path: Path) -> None:
    ref = write_profile(
        tmp_path,
        "schema_version: 1\nname: dup\nname: other\nversion: 1\ndescription: x\n",
    )
    with pytest.raises(ConfigurationError, match="duplicate key 'name'"):
        load_profile(ref, **SIZES)


def test_unhashable_yaml_key_is_a_configuration_error(tmp_path: Path) -> None:
    ref = write_profile(tmp_path, "schema_version: 1\n? [a, b]\n: 1\n")
    with pytest.raises(ConfigurationError, match="unhashable mapping key"):
        load_profile(ref, **SIZES)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("- not a mapping\n", "must be a YAML mapping"),
        ("schema_version: 2\nname: x\nversion: 1\ndescription: d\n", "schema_version"),
        ("schema_version: 1\nname: x\nversion: 1\ndescription: d\nbogus: 1\n", "bogus"),
        ("schema_version: 1\nname: [\n", "not valid YAML"),
        (
            "schema_version: 1\nname: x\nversion: 1\ndescription: d\n"
            "identifiers:\n  - {kind: a, pattern: '(', examples: [x]}\n",
            "does not compile",
        ),
        (
            "schema_version: 1\nname: x\nversion: 1\ndescription: d\n"
            "identifiers:\n  - {kind: a, pattern: 'a\\d', examples: [b1]}\n",
            "example 'b1' does not match",
        ),
        (
            "schema_version: 1\nname: x\nversion: 1\ndescription: d\n"
            "identifiers:\n  - {kind: a, pattern: 'a\\d', examples: [a1],"
            " counter_examples: [xa2]}\n",
            "counter-example 'xa2' matches",
        ),
        (
            "schema_version: 1\nname: x\nversion: 1\ndescription: d\nidentifiers:\n"
            "  - {kind: a, pattern: 'a\\d', examples: [a1]}\n"
            "  - {kind: a, pattern: 'b\\d', examples: [b1]}\n",
            "Duplicate identifier kind 'a'",
        ),
        (
            "schema_version: 1\nname: x\nversion: 1\ndescription: d\n"
            "chunking: {chunk_size: 200, chunk_overlap: 200}\n",
            "chunk_overlap",
        ),
    ],
)
def test_invalid_profiles_are_refused(tmp_path: Path, body: str, message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        load_profile(write_profile(tmp_path, body), **SIZES)


def test_unreadable_oversized_and_binary_files_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="cannot be read"):
        load_profile(str(tmp_path / "missing.yaml"), **SIZES)
    big = tmp_path / "big.yaml"
    big.write_bytes(b"#" * (MAX_PROFILE_BYTES + 1))
    with pytest.raises(ConfigurationError, match="exceeds"):
        load_profile(str(big), **SIZES)
    binary = tmp_path / "bin.yaml"
    binary.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ConfigurationError, match="not valid YAML"):
        load_profile(str(binary), **SIZES)


def test_resolved_chunk_overlap_must_be_below_chunk_size() -> None:
    with pytest.raises(ConfigurationError, match="chunk_overlap"):
        load_profile(str(FIXTURES / "valid_min.yaml"), chunk_size=100, chunk_overlap=100)


def test_checksum_ignores_comments_and_tracks_fields(tmp_path: Path) -> None:
    original = (FIXTURES / "valid_tech.yaml").read_text(encoding="utf-8")
    recommented = "# another comment\n\n" + original.replace(
        "synonyms:", "# trailing remark\nsynonyms:"
    )
    assert load_profile(write_profile(tmp_path, recommented), **SIZES).checksum == (
        load("valid_tech").checksum
    )
    edited = original.replace("version: 2", "version: 3")
    assert load_profile(write_profile(tmp_path, edited), **SIZES).checksum != (
        load("valid_tech").checksum
    )


def test_analyzer_version_tracks_identifier_pattern_but_not_synonyms(tmp_path: Path) -> None:
    original = (FIXTURES / "valid_tech.yaml").read_text(encoding="utf-8")
    base = load("valid_tech")
    assert base.analyzer_version.startswith("a1-") and len(base.analyzer_version) == 19

    no_synonyms = original.replace("    - [colour, color]\n", "").replace("    - [car, bus]\n", "")
    same = load_profile(write_profile(tmp_path, no_synonyms), **SIZES)
    assert same.analyzer_version == base.analyzer_version
    assert same.checksum != base.checksum

    repatterned = original.replace("[A-Z]?\\b'", "[A-Z]{0,2}\\b'")
    assert repatterned != original
    changed = load_profile(write_profile(tmp_path, repatterned), **SIZES)
    assert changed.analyzer_version != base.analyzer_version


def test_chunker_version_tracks_resolved_size_and_overlap() -> None:
    base = load("valid_min")
    assert base.chunker_version.startswith("c1-")
    again = load_profile(str(FIXTURES / "valid_min.yaml"), **SIZES)
    assert again.chunker_version == base.chunker_version
    bigger = load_profile(str(FIXTURES / "valid_min.yaml"), chunk_size=1200, chunk_overlap=100)
    assert bigger.chunker_version != base.chunker_version
