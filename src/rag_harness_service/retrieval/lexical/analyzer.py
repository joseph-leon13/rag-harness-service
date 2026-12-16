"""The profile-driven text analyzer behind the lexical and identifier legs.

Algorithm, in this fixed order:
1. Unicode-normalize; 2. apply `char_map`; 3. resolve identifier spans (leftmost-longest,
non-overlapping) and emit each as one whole token plus its `\\w+` sub-tokens (a lone sub-token
identical to the whole token is not emitted twice); 4. split the rest with
`\\w+`; 5. casefold; 6. drop tokens that contain a surrogate or fall outside the length bounds;
7. drop stopwords, but never a token with a digit; 8. stem, but never a token with a digit or one
that came from an identifier span.
"""

import re
import unicodedata
from collections import Counter
from collections.abc import Mapping
from typing import Final

import snowballstemmer

from rag_harness_service.domain_profile.schema import DomainProfile, LoadedProfile
from rag_harness_service.models.domain import IdentifierOccurrence, LexicalTerm
from rag_harness_service.retrieval.config import digest
from rag_harness_service.retrieval.lexical.identifiers import IdentifierMatcher

ANALYZER_IMPL: Final = "analyzer/1"
# The exact pin from pyproject (a test checks it against the installed version). A constant, not a
# metadata lookup, so the source needs no dynamic-import-capable module.
STEMMER_PIN: Final = "snowballstemmer==3.1.1"
# Lucene's English stop set (33 words).
ENGLISH_MINIMAL: Final = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the their then "
    "there these they this to was will with".split()
)
_WORD = re.compile(r"\w+")


def compute_analyzer_version(profile: DomainProfile) -> str:
    """Everything that changes what is indexed; synonyms are query-time and stay out."""
    payload = {
        "impl": ANALYZER_IMPL,
        "analyzer": profile.analyzer.model_dump(mode="json"),
        "identifiers": [
            {"kind": spec.kind, "pattern": spec.pattern, "case": spec.case}
            for spec in profile.identifiers
        ],
        "stemmer": (STEMMER_PIN if profile.analyzer.stemmer == "english" else None),
        "unicode": unicodedata.unidata_version,
    }
    return "a1-" + digest(payload)[:16]


def _has_digit(token: str) -> bool:
    return any(char.isdigit() for char in token)


def _has_surrogate(token: str) -> bool:
    return any(unicodedata.category(char) == "Cs" for char in token)


class ProfileAnalyzer:
    """Implements the retrieval `TextAnalyzer` protocol for one profile."""

    def __init__(
        self,
        profile: DomainProfile,
        *,
        synonym_groups: Mapping[str, tuple[str, ...]] | None = None,
        version: str | None = None,
    ) -> None:
        self._spec = profile.analyzer
        self._matcher = IdentifierMatcher(profile.identifiers)
        self._table = {ord(key): value for key, value in self._spec.char_map.items()}
        self._stopwords = (
            ENGLISH_MINIMAL if self._spec.stopwords == "english_minimal" else frozenset()
        )
        self._synonym_groups = dict(synonym_groups or {})
        self._version = version or compute_analyzer_version(profile)

    @classmethod
    def from_loaded(cls, loaded: LoadedProfile) -> "ProfileAnalyzer":
        return cls(
            loaded.profile, synonym_groups=loaded.synonym_groups, version=loaded.analyzer_version
        )

    @property
    def version(self) -> str:
        return self._version

    @property
    def matcher(self) -> IdentifierMatcher:
        return self._matcher

    def normalize(self, text: str) -> str:
        """Steps 1 and 2: the form every identifier and token is matched on."""
        return unicodedata.normalize(self._spec.unicode_form, text).translate(self._table)

    def _keep(self, token: str) -> bool:
        return self._spec.min_token_chars <= len(
            token
        ) <= self._spec.max_token_chars and not _has_surrogate(token)

    def tokens(self, text: str) -> list[str]:
        normalized = self.normalize(text)
        spans = self._matcher.spans(normalized)
        out: list[str] = []
        # Snowball stemmers hold state between calls: one per call is thread-safe by construction.
        stemmer = snowballstemmer.stemmer("english") if self._spec.stemmer == "english" else None

        def emit_identifier_token(token: str) -> None:
            token = token.casefold()
            if self._keep(token):
                out.append(token)

        def emit_word(token: str) -> None:
            token = token.casefold()
            if not self._keep(token):
                return
            digit = _has_digit(token)
            if not digit and token in self._stopwords:
                return
            if not digit and stemmer is not None:
                token = stemmer.stemWord(token)
            out.append(token)

        # Text and spans interleave in document order so the token stream follows the text.
        cursor = 0
        for span in spans:
            for match in _WORD.finditer(normalized[cursor : span.start]):
                emit_word(match.group())
            whole = span.value.casefold()
            emit_identifier_token(span.value)
            parts = [match.group() for match in _WORD.finditer(normalized[span.start : span.end])]
            if len(parts) == 1 and parts[0].casefold() == whole:
                parts = []  # the whole token already is the only sub-token: no inflated tf
            for part in parts:
                emit_identifier_token(part)
            cursor = span.end
        for match in _WORD.finditer(normalized[cursor:]):
            emit_word(match.group())
        return out

    def term_frequencies(self, text: str) -> tuple[dict[str, int], int]:
        tokens = self.tokens(text)
        return dict(Counter(tokens)), len(tokens)

    def identifiers(self, text: str) -> tuple[IdentifierOccurrence, ...]:
        counts = Counter(
            (span.kind, span.value) for span in self._matcher.spans(self.normalize(text))
        )
        return tuple(
            IdentifierOccurrence(kind=kind, value=value, count=count)
            for (kind, value), count in sorted(counts.items())
        )

    def query_terms(self, text: str) -> tuple[LexicalTerm, ...]:
        terms: dict[str, LexicalTerm] = {}
        for token in self.tokens(text):
            group = self._synonym_groups.get(token, (token,))
            key = min(group)
            if key not in terms:
                terms[key] = LexicalTerm(key=key, members=group)
        return tuple(terms.values())

    def query_identifiers(self, text: str) -> tuple[str, ...]:
        seen: dict[str, None] = {}
        for span in self._matcher.spans(self.normalize(text)):
            seen.setdefault(span.value)
        return tuple(seen)

    def single_term(self, text: str) -> str | None:
        """The ONE analyzed token `text` stands for, else None. A profile entry that is itself
        an identifier counts as its whole identifier token, not as its sub-tokens."""
        normalized = self.normalize(text)
        whole_values = self._matcher.fullmatch_kinds(normalized)
        if whole_values:
            whole = next(iter(whole_values.values())).casefold()
            return whole if whole in self.tokens(text) else None
        tokens = self.tokens(text)
        return tokens[0] if len(tokens) == 1 else None
