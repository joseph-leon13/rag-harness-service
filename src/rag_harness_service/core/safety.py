"""PII redaction, untrusted-context wrapping, citation verification."""

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from rag_harness_service.models.domain import RetrievedChunk

REDACTION_TOKENS = {
    "card": "<redacted:card>",
    "email": "<redacted:email>",
    "ssn": "<redacted:ssn>",
}

# Card detection works on whole digit tokens joined by whitespace/dot/hyphen separators, never on
# arbitrary digit windows (those would redact long numbers whenever a window passes Luhn by chance).
_DIGIT_TOKEN: Final = re.compile(r"[0-9]+")
_CARD_SEPARATOR: Final = re.compile(r"[\s.-]+")
_CARD_MIN_DIGITS: Final = 13
_CARD_MAX_DIGITS: Final = 19
_CARD_MAX_TOKENS: Final = 6
_EMAIL: Final = re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_SSN: Final = re.compile(r"(?<![\d-])\d{3}-\d{2}-\d{4}(?![\d-])")
_CITATION: Final = re.compile(r"\[([A-Za-z0-9._-]{1,128})\](?!\()")  # (?!\() skips [x](url)
_RESERVED_TAG: Final = re.compile(r"<(?=/?\s*(?:untrusted_context|document)\b)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class RedactionResult:
    text: str
    counts: Mapping[str, int]

    @property
    def redacted(self) -> bool:
        return any(self.counts.values())


def luhn_valid(digits: str) -> bool:
    if not digits.isascii() or not digits.isdigit():
        return False
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char)
        if position % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def _redact_cards(text: str) -> tuple[str, int]:
    """Replace the union of all Luhn-valid runs of 13-19 digits (up to 6 separator-joined tokens).

    Every window of adjacent digit tokens is tested and overlapping valid windows are merged, so a
    leading quantity/year/id that happens to make a shorter prefix-led window Luhn-valid cannot end
    the redaction inside the real card and leave its tail visible. The price is that unrelated
    short number groups next to a card may be redacted with it (over-redaction is the safe side).
    Back-to-back but non-overlapping cards stay separate redactions.
    """
    tokens = list(_DIGIT_TOKEN.finditer(text))
    spans: list[tuple[int, int]] = []  # inclusive token-index ranges that pass Luhn
    for index in range(len(tokens)):
        digits = ""
        for end in range(index, min(index + _CARD_MAX_TOKENS, len(tokens))):
            if end > index and not _CARD_SEPARATOR.fullmatch(
                text[tokens[end - 1].end() : tokens[end].start()]
            ):
                break
            digits += tokens[end].group(0)
            if len(digits) > _CARD_MAX_DIGITS:
                break
            if len(digits) >= _CARD_MIN_DIGITS and luhn_valid(digits):
                spans.append((index, end))
    merged: list[tuple[int, int]] = []
    for start, end in spans:  # already ordered by start
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    pieces: list[str] = []
    cursor = 0
    for start, end in merged:
        pieces.append(text[cursor : tokens[start].start()])
        pieces.append(REDACTION_TOKENS["card"])
        cursor = tokens[end].end()
    pieces.append(text[cursor:])
    return "".join(pieces), len(merged)


def redact_pii(text: str) -> RedactionResult:
    """Card numbers are redacted only when Luhn-valid, so order numbers survive."""
    counts = {"card": 0, "email": 0, "ssn": 0}

    text, counts["card"] = _redact_cards(text)
    text, counts["email"] = _EMAIL.subn(REDACTION_TOKENS["email"], text)
    text, counts["ssn"] = _SSN.subn(REDACTION_TOKENS["ssn"], text)
    return RedactionResult(text=text, counts={k: v for k, v in counts.items() if v})


def _neutralise(text: str) -> str:
    return _RESERVED_TAG.sub("&lt;", text)


def _attr(value: str) -> str:
    return value.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;")


def wrap_untrusted_context(chunks: Sequence[RetrievedChunk]) -> str:
    """Wrap retrieved text in a data block. Chunk text cannot close or forge the block."""
    parts = ["<untrusted_context>"]
    for chunk in chunks:
        parts.append(
            f'<document doc_id="{_attr(chunk["doc_id"])}" chunk_id="{_attr(chunk["chunk_id"])}" '
            f'score="{chunk["score"]:.4f}">\n{_neutralise(chunk["text"])}\n</document>'
        )
    parts.append("</untrusted_context>")
    return "\n".join(parts)


@dataclass(frozen=True, slots=True)
class CitationCheck:
    cited_doc_ids: tuple[str, ...]  # unique, first-seen order
    unknown_citations: tuple[str, ...]

    @property
    def verified(self) -> bool:
        return not self.unknown_citations


def verify_citations(answer: str, retrieved_doc_ids: Collection[str]) -> CitationCheck:
    """Numeric references like [1] count as unknown on purpose (conservative)."""
    cited = tuple(dict.fromkeys(_CITATION.findall(answer)))
    known = set(retrieved_doc_ids)
    return CitationCheck(
        cited_doc_ids=cited,
        unknown_citations=tuple(c for c in cited if c not in known),
    )
