"""BM25 as a pure function: the brute-force reference both backends are tested against.

    score(chunk) = sum over term groups g of idf_g * tf*(k1+1) / (tf + k1*(1 - b + b*len/avgdl))
    idf_g        = ln(1 + (N - df + 0.5) / (df + 0.5))

N, avgdl and every df are computed over exactly the chunks handed in (the VISIBLE set: the caller
has already applied tenant, classification, embedding identity and analyzer version), so a chunk
the caller cannot read never changes a score. A group of synonyms is ONE term: its tf in a chunk
is the sum of its members' tfs and its df counts the chunks containing ANY member. Terms are
deduplicated by key and summed in sorted key order, the same order the backends use.
"""

import math
from collections.abc import Hashable, Mapping, Sequence

from rag_harness_service.models.domain import LexicalTerm


def idf(total: int, document_frequency: int) -> float:
    return math.log(1.0 + (total - document_frequency + 0.5) / (document_frequency + 0.5))


def term_score(
    weight: float, tf: float, length: int, average_length: float, *, k1: float, b: float
) -> float:
    return weight * tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * length / average_length))


def unique_terms(terms: Sequence[LexicalTerm]) -> list[LexicalTerm]:
    """One entry per group key (the first wins), in sorted key order."""
    by_key: dict[str, LexicalTerm] = {}
    for term in terms:
        by_key.setdefault(term.key, term)
    return [by_key[key] for key in sorted(by_key)]


def bm25_scores[Key: Hashable](
    terms: Sequence[LexicalTerm],
    chunks: Mapping[Key, tuple[Mapping[str, int], int]],
    *,
    k1: float,
    b: float,
) -> dict[Key, float]:
    """Score every chunk of `chunks` (key -> (term -> tf, term_count)) that matches at least one
    term. Zero-length chunks count toward N and avgdl and can never match."""
    if not chunks:
        return {}
    total = len(chunks)
    average_length = sum(length for _, length in chunks.values()) / total
    groups = unique_terms(terms)
    frequencies: list[dict[Key, int]] = []
    for group in groups:
        per_chunk: dict[Key, int] = {}
        for key, (term_tfs, _length) in chunks.items():
            tf = sum(term_tfs.get(member, 0) for member in set(group.members))
            if tf > 0:
                per_chunk[key] = tf
        frequencies.append(per_chunk)
    scores: dict[Key, float] = {}
    for per_chunk in frequencies:
        weight = idf(total, len(per_chunk))
        for key, tf in per_chunk.items():
            length = chunks[key][1]
            scores[key] = scores.get(key, 0.0) + term_score(
                weight, float(tf), length, average_length, k1=k1, b=b
            )
    return scores
