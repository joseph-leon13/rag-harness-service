"""BM25 and identifier search contract of VectorRepository, run on the in-memory reference AND on
Postgres. The corpora are built by the shipped analyzer, so terms, term counts and identifiers are
what ingestion would store.

The tests that matter most are the "absence" ones: a user's scores must not move when a document
they cannot see (another classification, another tenant, another analyzer, another model) is
added, and a selective filter must never starve the result list.
"""

import dataclasses
import math

import pytest

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.core.text import UnstorableTextError
from rag_harness_service.models.domain import IdentifierOccurrence, LexicalTerm
from rag_harness_service.repositories.base import Bm25Params
from tests.authzhelpers import scope_allowing, scope_for
from tests.lexicalhelpers import (
    DIM,
    MODEL,
    QUERY,
    analyzer,
    assert_rankings_equivalent,
    brute_force,
    corpus_chunks,
    indexed_chunk,
    terms_of_text,
)

ALL = frozenset(Classification)
LOW = frozenset({Classification.PUBLIC, Classification.INTERNAL})
PARAMS = (Bm25Params(k1=1.2, b=0.75), Bm25Params(k1=2.0, b=0.3), Bm25Params(k1=0.9, b=1.0))
QUERIES = (
    "timeout",
    "server timeout retry",
    "cache index query payload gateway",
    "ERR-4031 timeout",
    "unknownwordnobodyhas",
    "latency latency queue",
)


async def put(repo, tenant, doc, chunks, **kwargs):
    kwargs.setdefault("owner_user_id", "owner")
    kwargs.setdefault("source_name", f"{doc}.txt")
    return await repo.upsert_document(tenant, doc, chunks, **kwargs)


async def load_corpus(repo, tenant="t1", **kwargs):
    chunks = []
    for document in corpus_chunks(tenant, **kwargs):
        await put(repo, tenant, document[0].doc_id, document)
        chunks.extend(document)
    return chunks


async def lexical(repo, terms, *, tenant="t1", allowed=LOW, top_k=1000, params=PARAMS[0], **kw):
    return await repo.search_lexical(
        tenant,
        terms,
        analyzer_version=kw.pop("analyzer_version", analyzer().version),
        embedding_model=kw.pop("model", MODEL),
        query_embedding=kw.pop("query", QUERY),
        scope=scope_allowing(tenant, allowed),
        top_k=top_k,
        params=params,
    )


async def identifiers(repo, values, *, tenant="t1", allowed=LOW, top_k=1000, **kw):
    return await repo.search_identifiers(
        tenant,
        values,
        analyzer_version=kw.pop("analyzer_version", analyzer().version),
        embedding_model=kw.pop("model", MODEL),
        query_embedding=kw.pop("query", QUERY),
        scope=scope_allowing(tenant, allowed),
        top_k=top_k,
    )


terms_of = terms_of_text


# ------------------------------------------------------------- equals the brute-force reference


@pytest.mark.parametrize("allowed", [LOW, ALL], ids=["low", "all"])
@pytest.mark.parametrize("params", PARAMS, ids=["std", "low-b", "full-b"])
async def test_the_lexical_search_equals_the_brute_force_reference(repos, allowed, params):
    chunks = await load_corpus(repos.vectors)

    checked = 0
    for text in QUERIES:
        terms = terms_of(text)
        expected = brute_force(chunks, terms, allowed=allowed, k1=params.k1, b=params.b)
        hits = await lexical(repos.vectors, terms, allowed=allowed, params=params)
        assert_rankings_equivalent(hits, expected)
        checked += len(expected)
    assert checked > 20  # the fixture really matches something


async def test_the_lexical_hit_carries_both_scores_and_no_postings(repos):
    await load_corpus(repos.vectors)

    hits = await lexical(repos.vectors, terms_of("server timeout"))

    assert hits
    for hit in hits:
        assert hit.chunk.terms == {} and hit.chunk.identifiers == ()
        assert hit.chunk.analyzer_version == analyzer().version
        assert hit.chunk.classification in LOW
        expected_dense = sum(a * b for a, b in zip(hit.chunk.embedding, QUERY, strict=True)) / (
            math.sqrt(sum(a * a for a in hit.chunk.embedding))
            * math.sqrt(sum(q * q for q in QUERY))
        )
        assert hit.dense_score == pytest.approx(expected_dense, abs=1e-6)
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)


async def test_a_zero_query_vector_scores_dense_zero_and_still_ranks_lexically(repos):
    await load_corpus(repos.vectors)

    hits = await lexical(repos.vectors, terms_of("timeout"), query=(0.0, 0.0, 0.0))

    assert hits and all(hit.dense_score == 0.0 for hit in hits)
    assert_rankings_equivalent(hits, await lexical(repos.vectors, terms_of("timeout")))


@pytest.mark.parametrize("top_k", [0, -3])
async def test_a_non_positive_top_k_or_no_terms_returns_nothing(repos, top_k):
    await load_corpus(repos.vectors)

    assert await lexical(repos.vectors, terms_of("timeout"), top_k=top_k) == []
    assert await lexical(repos.vectors, (), top_k=5) == []
    assert await identifiers(repos.vectors, ["E1042"], top_k=top_k) == []
    assert await identifiers(repos.vectors, [], top_k=5) == []


async def test_a_query_vector_of_another_dimension_matches_nothing(repos):
    await load_corpus(repos.vectors)

    assert await lexical(repos.vectors, terms_of("timeout"), query=(1.0, 0.0)) == []
    assert await lexical(repos.vectors, terms_of("timeout"), query=()) == []
    assert await lexical(repos.vectors, terms_of("timeout"), model="other-model") == []


async def test_equal_scores_are_ordered_by_chunk_id_and_cut_canonically(repos):
    """Thirty-eight identical chunks tie exactly; the top five are the five smallest chunk ids,
    however the backend fetched them. Chunk ids run OPPOSITE to doc ids and the smallest are
    inserted last, so neither insertion order nor a doc-ordered scan can hand the cut the right
    answer by luck."""
    repo = repos.vectors
    total = 38
    for number in range(total):
        doc = f"e{number:02d}"
        chunk = dataclasses.replace(
            indexed_chunk("t1", doc, 0, "alpha"), chunk_id=f"k{total - 1 - number:02d}#00000"
        )
        await put(repo, "t1", doc, [chunk])

    hits = await lexical(repo, terms_of("alpha"), top_k=5)

    assert [hit.chunk.chunk_id for hit in hits] == [f"k{n:02d}#00000" for n in range(5)]


# ------------------------------------------------------- statistics: the "absence" invariant


async def dense_restricted_document(repo, tenant, doc="secret"):
    chunks = [
        indexed_chunk(
            tenant,
            doc,
            i,
            "timeout timeout retry server " * 3,
            classification=Classification.RESTRICTED,
        )
        for i in range(6)
    ]
    await put(repo, tenant, doc, chunks)


async def stale_analyzer_document(repo, tenant):
    chunks = [
        indexed_chunk(tenant, "stale", i, "timeout retry server timeout", analyzer_version="a1-old")
        for i in range(5)
    ]
    await put(repo, tenant, "stale", chunks)


async def other_model_document(repo, tenant):
    chunks = [
        indexed_chunk(tenant, "other", i, "timeout retry server timeout", model="m2")
        for i in range(5)
    ]
    await put(repo, tenant, "other", chunks)


async def attribute_hidden_document(repo, tenant, **attributes):
    """A PUBLIC document the test principal (clearance only, no attributes) cannot read."""
    chunks = [
        dataclasses.replace(
            indexed_chunk(tenant, "scoped", i, "timeout timeout retry server " * 3), **attributes
        )
        for i in range(6)
    ]
    await put(repo, tenant, "scoped", chunks)


ADDITIONS = {
    "restricted_same_tenant": lambda repo: dense_restricted_document(repo, "t1"),
    "other_department": lambda repo: attribute_hidden_document(repo, "t1", department="sales"),
    "other_region": lambda repo: attribute_hidden_document(repo, "t1", region="emea"),
    "gate_tag_not_held": lambda repo: attribute_hidden_document(
        repo, "t1", tags=frozenset({"legal-hold"})
    ),
    "every_hiding_dimension_at_once": lambda repo: attribute_hidden_document(
        repo, "t1", department="sales", region="emea", tags=frozenset({"hr-only", "plain"})
    ),
    "same_document_in_another_tenant": lambda repo: dense_restricted_document(repo, "t2"),
    "stale_analyzer": lambda repo: stale_analyzer_document(repo, "t1"),
    "another_embedding_model": lambda repo: other_model_document(repo, "t1"),
}


@pytest.mark.parametrize("addition", sorted(ADDITIONS))
async def test_a_document_the_user_cannot_search_never_moves_a_score(repos, addition):
    repo = repos.vectors
    await load_corpus(repo)
    queries = [terms_of(text) for text in QUERIES]
    before = [await lexical(repo, terms) for terms in queries]
    before_ids = [await identifiers(repo, ["ERR-4031", "E1042"])]

    await ADDITIONS[addition](repo)

    after = [await lexical(repo, terms) for terms in queries]
    after_ids = [await identifiers(repo, ["ERR-4031", "E1042"])]
    for old, new in zip(before, after, strict=True):
        assert [(h.chunk.chunk_id, h.score) for h in new] == [
            (h.chunk.chunk_id, h.score) for h in old
        ]
    assert [(h.chunk.chunk_id, h.score) for h in after_ids[0]] == [
        (h.chunk.chunk_id, h.score) for h in before_ids[0]
    ]
    assert any(before)  # the comparison above is not vacuous


async def test_holding_the_attribute_brings_the_document_into_the_statistics(repos):
    """The other direction of the invariance: a principal who holds the department sees the
    document, and every statistic is then the brute-force one over the corpus plus that document."""
    repo = repos.vectors
    chunks = await load_corpus(repo)
    await attribute_hidden_document(repo, "t1", department="sales")
    scoped = [
        dataclasses.replace(
            indexed_chunk("t1", "scoped", i, "timeout timeout retry server " * 3),
            department="sales",
        )
        for i in range(6)
    ]
    terms = terms_of("timeout server")
    holder = scope_for("t1", Classification.INTERNAL, departments=frozenset({"sales"}))

    hits = await repo.search_lexical(
        "t1",
        terms,
        analyzer_version=analyzer().version,
        embedding_model=MODEL,
        query_embedding=QUERY,
        scope=holder,
        top_k=1000,
        params=PARAMS[0],
    )

    assert_rankings_equivalent(
        hits, brute_force([*chunks, *scoped], terms, allowed=LOW, k1=1.2, b=0.75)
    )
    assert any(hit.chunk.doc_id == "scoped" for hit in hits)
    assert all(hit.chunk.department in (None, "sales") for hit in hits)


async def test_reclassifying_a_document_changes_its_visibility_and_the_statistics(repos):
    repo = repos.vectors
    chunks = await load_corpus(repo)
    terms = terms_of("timeout server")
    secret = next(c.doc_id for c in chunks if c.classification is Classification.RESTRICTED)

    await repo.reclassify_document("t1", secret, Classification.PUBLIC)

    moved = [
        dataclasses.replace(c, classification=Classification.PUBLIC) if c.doc_id == secret else c
        for c in chunks
    ]
    assert_rankings_equivalent(
        await lexical(repo, terms), brute_force(moved, terms, allowed=LOW, k1=1.2, b=0.75)
    )


# ------------------------------------------------------ selective filters never under-return


async def hidden_and_visible(repo, *, hidden_text, visible_text):
    hidden = [
        indexed_chunk("t1", "hidden", i, hidden_text, classification=Classification.RESTRICTED)
        for i in range(500)
    ]
    await put(repo, "t1", "hidden", hidden)
    for number in range(3):
        doc = f"visible{number}"
        await put(repo, "t1", doc, [indexed_chunk("t1", doc, 0, visible_text(number))])


async def test_the_lexical_filter_runs_before_the_limit(repos):
    repo = repos.vectors
    await hidden_and_visible(
        repo,
        hidden_text="alpha alpha alpha alpha alpha",
        visible_text=lambda n: "alpha " + "filler " * (n + 1) + "words here and there",
    )

    hits = await lexical(repo, terms_of("alpha"), top_k=3)

    assert sorted(h.chunk.doc_id for h in hits) == ["visible0", "visible1", "visible2"]
    assert all(h.score > 0 for h in hits)


async def test_the_identifier_filter_runs_before_the_limit(repos):
    repo = repos.vectors
    await hidden_and_visible(
        repo,
        hidden_text="E1042 E1042 ERR-4031 v2.3.1 ABC-1234",
        visible_text=lambda n: f"see E1042 note {n}",
    )

    hits = await identifiers(repo, ["E1042", "ERR-4031", "v2.3.1", "ABC-1234"], top_k=3)

    assert sorted(h.chunk.doc_id for h in hits) == ["visible0", "visible1", "visible2"]


# ------------------------------------------------------------------------- synonym groups


async def test_a_synonym_group_scores_as_one_term(repos):
    """tf is the sum over members and df counts chunks holding ANY member."""
    repo = repos.vectors
    texts = {
        "c0": "automobile",
        "c1": "carriage carriage",
        "c2": "automobile carriage",
        "c3": "bus",
    }
    for doc, text in texts.items():
        await put(repo, "t1", doc, [indexed_chunk("t1", doc, 0, text)])
    members = tuple(sorted({analyzer().tokens("automobile")[0], analyzer().tokens("carriage")[0]}))
    group = LexicalTerm(key=min(members), members=members)
    a, b = members

    hits = await lexical(repo, (group,), params=Bm25Params(k1=1.2, b=0.75))

    n, df, avgdl, k1, bb = 4, 3, 6 / 4, 1.2, 0.75
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    tf_len = {"c0": (1, 1), "c1": (2, 2), "c2": (2, 2), "c3": (0, 1)}
    expected = {
        doc + "#00000": idf * tf * (k1 + 1) / (tf + k1 * (1 - bb + bb * length / avgdl))
        for doc, (tf, length) in tf_len.items()
        if tf
    }
    assert {h.chunk.chunk_id: h.score for h in hits} == pytest.approx(expected, rel=1e-9)
    separately = await lexical(repo, (LexicalTerm(a, (a,)), LexicalTerm(b, (b,))))
    assert {h.chunk.chunk_id: h.score for h in separately} != pytest.approx(expected, rel=1e-6)


async def test_duplicate_query_terms_count_once(repos):
    await load_corpus(repos.vectors)
    once = terms_of("timeout")

    assert_rankings_equivalent(
        await lexical(repos.vectors, once + once), await lexical(repos.vectors, once)
    )


# --------------------------------------------------------------------- analyzer versions


async def test_an_analyzer_version_mismatch_returns_nothing_and_is_counted_stale(repos):
    repo = repos.vectors
    await put(
        repo,
        "t1",
        "old",
        [
            indexed_chunk("t1", "old", i, "timeout server", analyzer_version="a1-old")
            for i in range(3)
        ],
    )

    assert await lexical(repo, terms_of("timeout")) == []
    assert await identifiers(repo, ["E1042"]) == []
    stale = await repo.count_stale_analyzer(
        "t1",
        analyzer_version=analyzer().version,
        embedding_model=MODEL,
        embedding_dim=DIM,
        scope=scope_allowing("t1", LOW),
    )
    assert stale == 3
    assert [
        h.chunk.chunk_id
        for h in await lexical(repo, terms_of("timeout"), analyzer_version="a1-old")
    ] == [
        "old#00000",
        "old#00001",
        "old#00002",
    ]


# ------------------------------------------------------------------ zero-length chunks


async def test_zero_length_chunks_count_in_n_and_avgdl(repos):
    repo = repos.vectors
    await put(repo, "t1", "hit", [indexed_chunk("t1", "hit", 0, "alpha")])
    for number in range(3):
        doc = f"empty{number}"
        await put(repo, "t1", doc, [indexed_chunk("t1", doc, 0, "the and of")])

    (hit,) = await lexical(repo, terms_of("alpha"), params=Bm25Params(k1=1.2, b=0.75))

    n, df, avgdl, k1, b = 4, 1, 0.25, 1.2, 0.75
    expected = math.log(1 + (n - df + 0.5) / (df + 0.5)) * (k1 + 1) / (1 + k1 * (1 - b + b / avgdl))
    assert hit.score == pytest.approx(expected, rel=1e-12)


# ------------------------------------------------------------ replacement, deletion, lifecycle


async def test_replacing_a_document_replaces_its_postings(repos):
    repo = repos.vectors
    await put(repo, "t1", "doc", [indexed_chunk("t1", "doc", 0, "alpha E1042")])
    assert [h.chunk.doc_id for h in await lexical(repo, terms_of("alpha"))] == ["doc"]

    await put(repo, "t1", "doc", [indexed_chunk("t1", "doc", 0, "beta ERR-4031")])

    assert await lexical(repo, terms_of("alpha")) == []
    assert await identifiers(repo, ["E1042"]) == []
    assert [h.chunk.doc_id for h in await lexical(repo, terms_of("beta"))] == ["doc"]
    assert [h.chunk.doc_id for h in await identifiers(repo, ["ERR-4031"])] == ["doc"]


async def test_deleting_a_document_removes_it_from_both_searches(repos):
    repo = repos.vectors
    await put(repo, "t1", "doc", [indexed_chunk("t1", "doc", 0, "alpha E1042")])

    await repo.delete_document("t1", "doc")

    assert await lexical(repo, terms_of("alpha")) == []
    assert await identifiers(repo, ["E1042"]) == []


async def test_tenants_never_see_each_others_postings(repos):
    repo = repos.vectors
    await put(repo, "t1", "doc", [indexed_chunk("t1", "doc", 0, "alpha E1042")])

    assert await lexical(repo, terms_of("alpha"), tenant="t2") == []
    assert await identifiers(repo, ["E1042"], tenant="t2") == []


async def test_another_tenants_same_named_documents_never_move_this_tenants_scores(repos):
    """The other tenant reuses the same doc ids and chunk ids with posting-heavy text on the same
    terms. Its writes, replacements and deletes must leave this tenant's scores, identifier hits
    and statistics exactly as they were."""
    repo = repos.vectors
    for doc, text in (("a", "alpha beta E1042"), ("b", "alpha alpha gamma"), ("c", "delta")):
        await put(repo, "t1", doc, [indexed_chunk("t1", doc, 0, text)])
    query = terms_of("alpha beta")

    def snapshot(hits):
        return [(h.chunk.chunk_id, h.score) for h in hits]

    before = snapshot(await lexical(repo, query))
    before_ids = snapshot(await identifiers(repo, ["E1042"]))
    assert len(before) == 2 and before_ids

    heavy = "alpha beta alpha beta alpha beta E1042 E1042"
    for doc in ("a", "b", "c", "x"):
        await put(repo, "t2", doc, [indexed_chunk("t2", doc, 0, heavy)])
    assert snapshot(await lexical(repo, query)) == before
    assert snapshot(await identifiers(repo, ["E1042"])) == before_ids

    for doc in ("a", "b"):
        await repo.delete_document("t2", doc)
    assert snapshot(await lexical(repo, query)) == before
    assert snapshot(await identifiers(repo, ["E1042"])) == before_ids
    assert [h.chunk.doc_id for h in await lexical(repo, query, tenant="t2")] == ["c", "x"]


# ------------------------------------------------------------------------------ identifiers


def with_identifiers(chunk, *occurrences):
    return dataclasses.replace(
        chunk, identifiers=tuple(IdentifierOccurrence(*o) for o in occurrences)
    )


async def test_identifier_hits_are_ordered_by_distinct_matches_then_occurrences_then_chunk_id(
    repos,
):
    repo = repos.vectors
    shapes = {
        "d0": [("error_code", "A1", 2)],
        "d1": [("error_code", "A1", 1), ("ticket", "B2", 1)],
        "d2": [("error_code", "A1", 5)],
        "d3": [("error_code", "A1", 2)],
        "d4": [("error_code", "C3", 9)],
        "d5": [("error_code", "A1", 1), ("version", "A1", 1)],  # one value under two kinds
    }
    for doc, occurrences in shapes.items():
        await put(
            repo, "t1", doc, [with_identifiers(indexed_chunk("t1", doc, 0, "the"), *occurrences)]
        )

    hits = await identifiers(repo, ["A1", "B2", "A1", "Z9"])

    assert [(h.chunk.doc_id, h.score) for h in hits] == [
        ("d1", 2.0),
        ("d2", 1.0),
        ("d0", 1.0),
        ("d3", 1.0),
        ("d5", 1.0),
    ]


async def test_the_identifier_cut_prefers_more_occurrences_over_a_smaller_chunk_id(repos):
    """Both chunks match one distinct value; the winner differs only by occurrences and has the
    LARGER chunk id, so a LIMIT applied before the occurrence tie-break would keep the wrong one."""
    repo = repos.vectors
    for doc, count in (("d0", 1), ("d1", 4), ("d2", 2)):
        chunk = with_identifiers(indexed_chunk("t1", doc, 0, "the"), ("error_code", "A1", count))
        await put(repo, "t1", doc, [chunk])

    assert [h.chunk.doc_id for h in await identifiers(repo, ["A1"], top_k=1)] == ["d1"]
    assert [h.chunk.doc_id for h in await identifiers(repo, ["A1"], top_k=2)] == ["d1", "d2"]


# ------------------------------------------------------------------------------------- NUL


@pytest.mark.parametrize("where", ["term", "identifier", "query_term", "query_value"])
async def test_a_nul_character_is_refused_identically_before_any_storage(repos, where):
    repo = repos.vectors
    good = indexed_chunk("t1", "doc", 0, "alpha E1042")
    with pytest.raises(UnstorableTextError):
        if where == "term":
            await put(
                repo, "t1", "doc", [dataclasses.replace(good, terms={"al\x00pha": 1}, term_count=1)]
            )
        elif where == "identifier":
            await put(repo, "t1", "doc", [with_identifiers(good, ("kind", "E1\x00042", 1))])
        elif where == "query_term":
            await lexical(repo, (LexicalTerm("a\x00", ("a\x00",)),))
        else:
            await identifiers(repo, ["E1\x00042"])
    assert await repo.get_document_unscoped("t1", "doc") is None
