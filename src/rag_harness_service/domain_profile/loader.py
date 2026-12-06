"""Profile loading. The signature is frozen in Phase 0; slice P implements it."""

from rag_harness_service.domain_profile.schema import LoadedProfile


def load_profile(ref: str, *, chunk_size: int, chunk_overlap: int) -> LoadedProfile:
    """Resolve `ref` (a built-in name or a file path) to a LoadedProfile.

    ConfigurationError on: an unreadable or >256 KB file; duplicate YAML keys; a schema violation;
    an identifier pattern that does not compile, matches "", fails an example or matches a
    counter-example; duplicate identifier kinds; a synonym entry or distinct side that does not
    analyze to exactly ONE token; a distinct pair merged by (a) the analyzer, (b) identifier
    normalization, or (c) the union-find closure of the synonym groups (the message names the
    chain)."""
    raise NotImplementedError("slice P")
