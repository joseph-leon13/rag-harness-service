"""Identifier spans: profile-declared patterns, resolved leftmost-longest and non-overlapping."""

import re
from dataclasses import dataclass

from rag_harness_service.domain_profile.schema import IdentifierSpec


@dataclass(frozen=True, slots=True)
class IdentifierSpan:
    kind: str
    start: int
    end: int
    value: str  # normalized per the kind's case rule


def normalize_identifier(text: str, case: str) -> str:
    if case == "upper":
        return text.upper()
    if case == "lower":
        return text.lower()
    return text


class IdentifierMatcher:
    """Compiled identifier patterns of one profile, in declaration order."""

    def __init__(self, specs: list[IdentifierSpec]) -> None:
        self._specs = tuple(specs)
        self._patterns = tuple(re.compile(spec.pattern) for spec in specs)

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(spec.kind for spec in self._specs)

    def spans(self, text: str) -> list[IdentifierSpan]:
        """Leftmost, then longest, then earliest-declared; spans never overlap."""
        found: list[tuple[int, int, int]] = []
        for index, pattern in enumerate(self._patterns):
            for match in pattern.finditer(text):
                if match.end() > match.start():
                    found.append((match.start(), -match.end(), index))
        found.sort()
        spans: list[IdentifierSpan] = []
        cursor = 0
        for start, negative_end, index in found:
            if start < cursor:
                continue
            end = -negative_end
            spec = self._specs[index]
            spans.append(
                IdentifierSpan(
                    kind=spec.kind,
                    start=start,
                    end=end,
                    value=normalize_identifier(text[start:end], spec.case),
                )
            )
            cursor = end
        return spans

    def fullmatch_kinds(self, text: str) -> dict[str, str]:
        """Kinds whose pattern matches all of `text` -> the normalized value."""
        return {
            spec.kind: normalize_identifier(text, spec.case)
            for spec, pattern in zip(self._specs, self._patterns, strict=True)
            if pattern.fullmatch(text)
        }
