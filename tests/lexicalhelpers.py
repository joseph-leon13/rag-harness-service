"""Shared helpers of the lexical tests: realistic indexed chunks built by the shipped analyzer, a
deterministic corpus, the brute-force expectation and the tolerant ranking comparison.

BM25 scores of the two backends agree to float rounding (Postgres `ln` and Python `math.log` may
differ by an ulp), so rankings are compared as `assert_rankings_equivalent`: scores within a
relative tolerance, and chunks whose scores are tied within it interchangeable in order."""

import math
import random
from collections.abc import Iterable, Sequence

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.domain_profile.loader import load_profile
from rag_harness_service.models.domain import ChunkRecord, LexicalTerm, SearchHit
from rag_harness_service.retrieval.lexical.analyzer import ProfileAnalyzer
from rag_harness_service.retrieval.lexical.bm25 import bm25_scores

MODEL = "m1"
DIM = 3
QUERY = (1.0, 0.5, 0.25)
RELATIVE_TOLERANCE = 1e-9

_ANALYZER: ProfileAnalyzer | None = None


def analyzer() -> ProfileAnalyzer:
    global _ANALYZER
    if _ANALYZER is None:
        loaded = load_profile("tech_docs", chunk_size=1000, chunk_overlap=100)
        _ANALYZER = ProfileAnalyzer.from_loaded(loaded)
    return _ANALYZER


def indexed_chunk(
    tenant: str,
    doc: str,
    index: int,
    text: str,
    *,
    classification: Classification = Classification.PUBLIC,
    model: str = MODEL,
    embedding: Sequence[float] = (1.0, 0.0, 0.0),
    analyzer_version: str | None = None,
) -> ChunkRecord:
    """A chunk whose terms, term_count and identifiers the analyzer derived from `text`."""
    tokenizer = analyzer()
    terms, term_count = tokenizer.term_frequencies(text)
    return ChunkRecord(
        tenant_id=tenant,
        doc_id=doc,
        chunk_id=f"{doc}#{index:05d}",
        text=text,
        embedding=tuple(embedding),
        classification=classification,
        embedding_model=model,
        analyzer_version=analyzer_version or tokenizer.version,
        terms=terms,
        term_count=term_count,
        identifiers=tokenizer.identifiers(text),
    )


def terms_of_text(text: str) -> tuple[LexicalTerm, ...]:
    return analyzer().query_terms(text)


WORDS = (
    "server timeout retry cache index query payload gateway tenant schema migration token "
    "latency queue worker backup restore replica shard cursor lock deadlock vacuum planner"
).split()
IDENTIFIERS = ("E1042", "ERR-4031", "v2.3.1", "ABC-1234", "0xDEADBEEF", "SKU-304")


def random_text(rng: random.Random) -> str:
    words = [rng.choice(WORDS) for _ in range(rng.randint(0, 14))]
    for _ in range(rng.randint(0, 2)):
        words.insert(rng.randint(0, len(words)), rng.choice(IDENTIFIERS))
    return " ".join(words)


def corpus_chunks(tenant: str, *, documents: int = 24, seed: int = 7) -> list[list[ChunkRecord]]:
    """Documents of one to three chunks, mixed classifications, some chunks all-stopword (length
    zero); the same seed gives the same corpus."""
    rng = random.Random(seed)
    levels = list(Classification)
    out: list[list[ChunkRecord]] = []
    for number in range(documents):
        doc = f"doc{number:03d}"
        level = levels[number % len(levels)]
        chunks = []
        for index in range(rng.randint(1, 3)):
            text = "the and of" if rng.random() < 0.12 else random_text(rng)
            chunks.append(indexed_chunk(tenant, doc, index, text, classification=level))
        out.append(chunks)
    return out


def brute_force(
    chunks: Iterable[ChunkRecord],
    terms: Sequence[LexicalTerm],
    *,
    allowed: frozenset[Classification],
    k1: float,
    b: float,
    model: str = MODEL,
    dim: int = DIM,
    analyzer_version: str | None = None,
) -> list[tuple[str, float]]:
    """The expectation from the pure reference: filter to the visible set, score, canonical sort.
    `(chunk_id, score)` pairs, all matches."""
    version = analyzer_version or analyzer().version
    visible = {
        (chunk.doc_id, chunk.chunk_id): (chunk.terms, chunk.term_count or 0)
        for chunk in chunks
        if chunk.classification in allowed
        and chunk.embedding_model == model
        and len(chunk.embedding) == dim
        and chunk.analyzer_version == version
    }
    scores = bm25_scores(terms, visible, k1=k1, b=b)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0][1], item[0][0]))
    return [(key[1], score) for key, score in ordered]


def _pairs(ranking: Sequence[SearchHit | tuple[str, float]]) -> list[tuple[str, float]]:
    return [
        (item.chunk.chunk_id, item.score) if isinstance(item, SearchHit) else item
        for item in ranking
    ]


def assert_rankings_equivalent(
    left: Sequence[SearchHit | tuple[str, float]],
    right: Sequence[SearchHit | tuple[str, float]],
    *,
    rel: float = RELATIVE_TOLERANCE,
    atol: float = 0.0,
) -> None:
    """Same chunks, scores within tolerance, and the same order except among chunks whose scores
    are tied within the tolerance (a tie may be broken either way by a float rounding)."""
    a, b = _pairs(left), _pairs(right)
    assert len(a) == len(b), f"lengths differ: {[i for i, _ in a]} vs {[i for i, _ in b]}"
    for position, ((id_a, score_a), (id_b, score_b)) in enumerate(zip(a, b, strict=True)):
        assert math.isclose(score_a, score_b, rel_tol=rel, abs_tol=atol), (
            f"score at rank {position}: {id_a}={score_a!r} vs {id_b}={score_b!r}"
        )
    start = 0
    while start < len(a):
        end = start + 1
        while end < len(a) and math.isclose(a[end][1], a[start][1], rel_tol=rel, abs_tol=atol):
            end += 1
        assert {i for i, _ in a[start:end]} == {i for i, _ in b[start:end]}, (
            f"the tied run at ranks {start}..{end - 1} holds different chunks: "
            f"{[i for i, _ in a[start:end]]} vs {[i for i, _ in b[start:end]]}"
        )
        start = end
