"""Profile loading: parse, validate, prove the profile self-consistent, derive the version stamps.

Profiles are trusted operator data, but a wrong one must fail at startup, never at query time.
"""

import importlib.resources
import re
from collections import deque
from pathlib import Path
from typing import Any, Final

import yaml
from pydantic import ValidationError

from rag_harness_service.core.exceptions import ConfigurationError
from rag_harness_service.domain_profile.schema import DomainProfile, LoadedProfile
from rag_harness_service.retrieval.config import digest
from rag_harness_service.retrieval.lexical.analyzer import ProfileAnalyzer, compute_analyzer_version

MAX_PROFILE_BYTES: Final = 256 * 1024
CHUNKER_IMPL: Final = "chunker/1"
# The exact pin from pyproject (a test checks it against the installed version).
SPLITTER_PIN: Final = "langchain-text-splitters==1.2.0"
_PROFILES_PACKAGE: Final = "rag_harness_service.domain_profile"


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that refuses a mapping key written twice (PyYAML keeps the last silently)."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen: set[Any] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=True)
            try:
                duplicate = key in seen
            except TypeError as exc:
                raise ConfigurationError(
                    f"Domain profile has an unhashable mapping key {key!r} (line "
                    f"{key_node.start_mark.line + 1}); keys must be scalars"
                ) from exc
            if duplicate:
                raise yaml.constructor.ConstructorError(
                    None, None, f"duplicate key {key!r}", key_node.start_mark
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def _builtin_resource(name: str) -> Any | None:
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        return None
    resource = importlib.resources.files(_PROFILES_PACKAGE) / "profiles" / f"{name}.yaml"
    return resource if resource.is_file() else None


def _read_source(ref: str) -> tuple[str, bytes]:
    name = ref.removeprefix("builtin:")
    resource = _builtin_resource(name)
    try:
        if resource is not None:
            return f"builtin:{name}", resource.read_bytes()
        path = Path(ref).expanduser().resolve()
        with path.open("rb") as handle:
            raw = handle.read(MAX_PROFILE_BYTES + 1)
    except OSError as exc:
        raise ConfigurationError(
            f"Domain profile {ref!r} is not a built-in name and cannot be read: {exc.strerror}"
        ) from exc
    if len(raw) > MAX_PROFILE_BYTES:
        raise ConfigurationError(f"Domain profile {ref!r} exceeds {MAX_PROFILE_BYTES} bytes")
    return str(path), raw


def _parse(source: str, raw: bytes) -> DomainProfile:
    if len(raw) > MAX_PROFILE_BYTES:
        raise ConfigurationError(f"Domain profile {source!r} exceeds {MAX_PROFILE_BYTES} bytes")
    try:
        document = yaml.load(raw.decode("utf-8"), Loader=_UniqueKeyLoader)  # noqa: S506
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise ConfigurationError(f"Domain profile {source!r} is not valid YAML: {exc}") from exc
    if not isinstance(document, dict):
        raise ConfigurationError(f"Domain profile {source!r} must be a YAML mapping")
    try:
        return DomainProfile.model_validate(document)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors(include_input=False)
        )
        raise ConfigurationError(f"Domain profile {source!r} is invalid: {problems}") from exc


def _check_identifiers(profile: DomainProfile) -> None:
    seen: set[str] = set()
    for spec in profile.identifiers:
        if spec.kind in seen:
            raise ConfigurationError(f"Duplicate identifier kind {spec.kind!r}")
        seen.add(spec.kind)
        try:
            pattern = re.compile(spec.pattern)
        except re.error as exc:
            raise ConfigurationError(
                f"Identifier {spec.kind!r}: pattern does not compile: {exc}"
            ) from exc
        if pattern.search("") is not None:
            raise ConfigurationError(f"Identifier {spec.kind!r}: pattern matches the empty string")
        for example in spec.examples:
            if pattern.fullmatch(example) is None:
                raise ConfigurationError(
                    f"Identifier {spec.kind!r}: example {example!r} does not match its pattern"
                )
        for counter in spec.counter_examples:
            if pattern.search(counter) is not None:
                raise ConfigurationError(
                    f"Identifier {spec.kind!r}: counter-example {counter!r} matches its pattern"
                )


def _term(analyzer: ProfileAnalyzer, text: str, where: str) -> str:
    term = analyzer.single_term(text)
    if term is None:
        raise ConfigurationError(f"{where}: {text!r} must analyze to exactly one token")
    return term


class _Components:
    """Union-find over analyzed synonym tokens, remembering one edge path per merge."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}
        self._edges: dict[str, list[str]] = {}

    def add(self, token: str) -> None:
        self._parent.setdefault(token, token)
        self._edges.setdefault(token, [])

    def find(self, token: str) -> str:
        self.add(token)
        while self._parent[token] != token:
            self._parent[token] = self._parent[self._parent[token]]
            token = self._parent[token]
        return token

    def union(self, left: str, right: str) -> None:
        self.add(left)
        self.add(right)
        self._edges[left].append(right)
        self._edges[right].append(left)
        self._parent[self.find(left)] = self.find(right)

    def chain(self, start: str, goal: str) -> list[str]:
        previous: dict[str, str | None] = {start: None}
        queue = deque([start])
        while queue:
            node = queue.popleft()
            if node == goal:
                break
            for neighbour in self._edges.get(node, []):
                if neighbour not in previous:
                    previous[neighbour] = node
                    queue.append(neighbour)
        path = [goal]
        while previous[path[-1]] is not None:
            path.append(previous[path[-1]])  # type: ignore[arg-type]
        return path[::-1]

    def groups(self) -> dict[str, tuple[str, ...]]:
        members: dict[str, list[str]] = {}
        for token in self._parent:
            members.setdefault(self.find(token), []).append(token)
        return {
            token: tuple(sorted(group))
            for group in members.values()
            if len(group) > 1
            for token in group
        }


def _resolve_synonyms(
    profile: DomainProfile, analyzer: ProfileAnalyzer
) -> dict[str, tuple[str, ...]]:
    components = _Components()
    for index, group in enumerate(profile.synonyms.groups):
        tokens = [_term(analyzer, entry, f"synonyms.groups[{index}]") for entry in group]
        for token in tokens:
            components.add(token)
        for left, right in zip(tokens, tokens[1:], strict=False):
            if left != right:
                components.union(left, right)

    matcher = analyzer.matcher
    for index, (left_text, right_text) in enumerate(profile.synonyms.distinct):
        where = f"synonyms.distinct[{index}]"
        left = _term(analyzer, left_text, where)
        right = _term(analyzer, right_text, where)
        left_kinds = matcher.fullmatch_kinds(analyzer.normalize(left_text))
        right_kinds = matcher.fullmatch_kinds(analyzer.normalize(right_text))
        for kind in left_kinds.keys() & right_kinds.keys():
            if left_kinds[kind] == right_kinds[kind]:
                raise ConfigurationError(
                    f"{where}: {left_text!r} and {right_text!r} normalize to the same "
                    f"{kind} identifier {left_kinds[kind]!r}"
                )
        if left == right:
            raise ConfigurationError(
                f"{where}: the analyzer merges {left_text!r} and {right_text!r} into {left!r}"
            )
        if components.find(left) == components.find(right):
            chain = " -> ".join(components.chain(left, right))
            raise ConfigurationError(
                f"{where}: {left_text!r} and {right_text!r} are merged by the synonym groups "
                f"({chain})"
            )
    return components.groups()


def _chunker_version(profile: DomainProfile, chunk_size: int, chunk_overlap: int) -> str:
    chunking = profile.chunking
    size = chunking.chunk_size if chunking.chunk_size is not None else chunk_size
    overlap = chunking.chunk_overlap if chunking.chunk_overlap is not None else chunk_overlap
    if overlap >= size:
        raise ConfigurationError(
            f"Resolved chunk_overlap {overlap} must be below chunk_size {size}"
        )
    payload = {
        "impl": CHUNKER_IMPL,
        "strategy": chunking.strategy,
        "chunk_size": size,
        "chunk_overlap": overlap,
        "table": chunking.table.model_dump(mode="json"),
        "splitter": SPLITTER_PIN,
    }
    return "c1-" + digest(payload)[:16]


def load_profile(ref: str, *, chunk_size: int, chunk_overlap: int) -> LoadedProfile:
    """Resolve `ref` (a built-in name or a file path) to a LoadedProfile.

    ConfigurationError on: an unreadable or >256 KB file; duplicate YAML keys; a schema violation;
    an identifier pattern that does not compile, matches "", fails an example or matches a
    counter-example; duplicate identifier kinds; a synonym entry or distinct side that does not
    analyze to exactly ONE token; a distinct pair merged by (a) the analyzer, (b) identifier
    normalization, or (c) the union-find closure of the synonym groups (the message names the
    chain)."""
    source, raw = _read_source(ref)
    profile = _parse(source, raw)
    _check_identifiers(profile)
    analyzer = ProfileAnalyzer(profile)
    synonym_groups = _resolve_synonyms(profile, analyzer)
    return LoadedProfile(
        profile=profile,
        source=source,
        checksum=digest(profile.model_dump(mode="json")),
        analyzer_version=compute_analyzer_version(profile),
        chunker_version=_chunker_version(profile, chunk_size, chunk_overlap),
        synonym_groups=synonym_groups,
    )
