"""Lexical storage contract of VectorRepository: the upsert validation rules, stamps, parent
blocks, stale-analyzer counting and document listing. Every test runs on the in-memory reference
AND on Postgres, which is where a divergence from the reference would show up.

Where the two backends could differ, and the test that pins each:
 * list_document_ids orders by Python codepoint; Postgres uses COLLATE "C" on the ORDER BY and on
   the `after` comparison (test_list_document_ids_orders_by_codepoint_and_pages_with_after).
 * a search hit must NOT carry terms/identifiers (SQL never selects postings with a hit); the
   reference strips them explicitly (test_search_hits_never_carry_postings_but_keep_the_stamp...).
 * every ValueError must be raised BEFORE any write; both backends validate before locking.

Postings (terms and identifiers) are written by the lexical slice: until it lands, the Postgres
repository refuses to store them, so the tests that need postings run on the reference only
(`postings_supported`), and the lexical slice lifts that guard.
"""

import dataclasses
from collections.abc import Sequence

import pytest

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.models.domain import ChunkRecord, IdentifierOccurrence, ParentBlock

ALL = frozenset(Classification)
LOW = frozenset({Classification.PUBLIC, Classification.INTERNAL})
MODEL = "m1"
AV = "a1-testtesttesttest"


def postings_supported(repos) -> bool:
    """False while the Postgres backend cannot yet store terms or identifiers (lexical slice)."""
    return repos.backend == "memory"


def chunk(
    tenant: str,
    doc: str,
    index: int,
    *,
    embedding: Sequence[float] = (1.0, 0.0),
    classification: Classification = Classification.PUBLIC,
    model: str = MODEL,
    analyzer: str | None = AV,
    terms: dict[str, int] | None = None,
    term_count: int | None = -1,
    identifiers: tuple[IdentifierOccurrence, ...] = (),
    parent_id: str | None = None,
) -> ChunkRecord:
    if terms is None:
        terms = {}  # stamped but posting-free by default: storable on both backends
    if term_count == -1:
        term_count = sum(terms.values()) if analyzer is not None else None
    return ChunkRecord(
        tenant_id=tenant,
        doc_id=doc,
        chunk_id=f"{doc}#{index:05d}",
        text=f"{doc} {index}",
        embedding=tuple(embedding),
        classification=classification,
        embedding_model=model,
        analyzer_version=analyzer,
        terms=terms,
        term_count=term_count,
        identifiers=identifiers,
        parent_id=parent_id,
    )


async def upsert(repo, tenant, doc, chunks, **kwargs):
    kwargs.setdefault("owner_user_id", "owner")
    kwargs.setdefault("source_name", f"{doc}.txt")
    return await repo.upsert_document(tenant, doc, chunks, **kwargs)


# --------------------------------------------------------------------------- validation rules

BAD_UPSERTS = {
    "chunks_disagree_on_analyzer": lambda t, d: (
        [chunk(t, d, 0), chunk(t, d, 1, analyzer="a1-other")],
        {},
    ),
    "one_chunk_unstamped_one_stamped": lambda t, d: (
        [chunk(t, d, 0), chunk(t, d, 1, analyzer=None)],
        {},
    ),
    "empty_analyzer_version": lambda t, d: ([chunk(t, d, 0, analyzer="")], {}),
    "empty_chunker_version": lambda t, d: ([chunk(t, d, 0)], {"chunker_version": ""}),
    "term_count_too_small": lambda t, d: ([chunk(t, d, 0, term_count=2)], {}),
    "term_count_missing_when_stamped": lambda t, d: ([chunk(t, d, 0, term_count=None)], {}),
    "term_frequency_zero": lambda t, d: ([chunk(t, d, 0, terms={"alpha": 0}, term_count=0)], {}),
    "term_frequency_negative": lambda t, d: (
        [chunk(t, d, 0, terms={"alpha": -1, "beta": 2}, term_count=1)],
        {},
    ),
    "empty_term": lambda t, d: ([chunk(t, d, 0, terms={"": 1}, term_count=1)], {}),
    "terms_without_stamp": lambda t, d: (
        [chunk(t, d, 0, analyzer=None, terms={"alpha": 1}, term_count=None)],
        {},
    ),
    "term_count_without_stamp": lambda t, d: (
        [chunk(t, d, 0, analyzer=None, terms={}, term_count=0)],
        {},
    ),
    "identifiers_without_stamp": lambda t, d: (
        [chunk(t, d, 0, analyzer=None, identifiers=(IdentifierOccurrence("sku", "A1", 1),))],
        {},
    ),
    "identifier_count_zero": lambda t, d: (
        [chunk(t, d, 0, identifiers=(IdentifierOccurrence("sku", "A1", 0),))],
        {},
    ),
    "identifier_empty_value": lambda t, d: (
        [chunk(t, d, 0, identifiers=(IdentifierOccurrence("sku", "", 1),))],
        {},
    ),
    "identifier_empty_kind": lambda t, d: (
        [chunk(t, d, 0, identifiers=(IdentifierOccurrence("", "A1", 1),))],
        {},
    ),
    "identifier_repeats_in_chunk": lambda t, d: (
        [
            chunk(
                t,
                d,
                0,
                identifiers=(
                    IdentifierOccurrence("sku", "A1", 1),
                    IdentifierOccurrence("sku", "A1", 2),
                ),
            )
        ],
        {},
    ),
    "parent_id_names_no_block": lambda t, d: ([chunk(t, d, 0, parent_id="p1")], {}),
    "parent_id_names_a_block_that_is_not_provided": lambda t, d: (
        [chunk(t, d, 0, parent_id="missing")],
        {"parents": [ParentBlock("p1", "text")]},
    ),
    "parent_block_unreferenced": lambda t, d: (
        [chunk(t, d, 0)],
        {"parents": [ParentBlock("p1", "text")]},
    ),
    "parent_ids_repeat": lambda t, d: (
        [chunk(t, d, 0, parent_id="p1")],
        {"parents": [ParentBlock("p1", "a"), ParentBlock("p1", "b")]},
    ),
    "parent_id_outside_the_pattern": lambda t, d: (
        [chunk(t, d, 0, parent_id="has space")],
        {"parents": [ParentBlock("has space", "text")]},
    ),
    "parent_id_too_long": lambda t, d: (
        [chunk(t, d, 0, parent_id="p" * 161)],
        {"parents": [ParentBlock("p" * 161, "text")]},
    ),
}


@pytest.mark.parametrize("case", sorted(BAD_UPSERTS))
async def test_invalid_lexical_data_is_refused_and_nothing_is_written(repos, case):
    repo = repos.vectors
    chunks, kwargs = BAD_UPSERTS[case]("t1", "doc")

    with pytest.raises(ValueError):
        await upsert(repo, "t1", "doc", chunks, **kwargs)

    assert await repo.get_document("t1", "doc") is None
    assert await repo.count("t1") == 0


async def test_a_refused_replacement_keeps_the_old_document_untouched(repos):
    repo = repos.vectors
    await upsert(
        repo,
        "t1",
        "doc",
        [chunk("t1", "doc", 0, parent_id="p1")],
        parents=[ParentBlock("p1", "old parent")],
        chunker_version="c1-old",
    )

    with pytest.raises(ValueError):
        await upsert(
            repo,
            "t1",
            "doc",
            [chunk("t1", "doc", 0, term_count=99)],
            parents=[],
            chunker_version="c1-new",
        )

    info = await repo.get_document("t1", "doc")
    assert (info.analyzer_version, info.chunker_version) == (AV, "c1-old")
    assert await repo.get_parent_blocks("t1", [("doc", "p1")], allowed_classifications=ALL) == {
        ("doc", "p1"): "old parent"
    }


async def test_data_without_a_lexical_stamp_is_valid_and_has_null_stamps(repos):
    repo = repos.vectors

    await upsert(repo, "t1", "plain", [chunk("t1", "plain", 0, analyzer=None)])

    info = await repo.get_document("t1", "plain")
    assert (info.analyzer_version, info.chunker_version) == (None, None)


# ------------------------------------------------------------------------------------- stamps


async def test_the_document_row_carries_both_stamps(repos):
    repo = repos.vectors

    await upsert(repo, "t1", "doc", [chunk("t1", "doc", 0)], chunker_version="c1-abc")

    info = await repo.get_document("t1", "doc")
    assert (info.analyzer_version, info.chunker_version) == (AV, "c1-abc")


async def test_a_replacement_restamps_and_reclassify_keeps_the_stamps_and_parents(repos):
    repo = repos.vectors
    await upsert(
        repo,
        "t1",
        "doc",
        [chunk("t1", "doc", 0, parent_id="p1")],
        parents=[ParentBlock("p1", "parent text")],
        chunker_version="c1-one",
    )

    await repo.reclassify_document("t1", "doc", Classification.CONFIDENTIAL)

    info = await repo.get_document("t1", "doc")
    assert (info.analyzer_version, info.chunker_version) == (AV, "c1-one")
    assert info.classification is Classification.CONFIDENTIAL
    assert await repo.get_parent_blocks("t1", [("doc", "p1")], allowed_classifications=ALL) == {
        ("doc", "p1"): "parent text"
    }

    await upsert(
        repo,
        "t1",
        "doc",
        [chunk("t1", "doc", 0, analyzer="a1-newer")],
        chunker_version="c1-two",
    )
    info = await repo.get_document("t1", "doc")
    assert (info.analyzer_version, info.chunker_version) == ("a1-newer", "c1-two")
    # the replacement carried no parent blocks: the old ones are gone with the old chunks
    assert await repo.get_parent_blocks("t1", [("doc", "p1")], allowed_classifications=ALL) == {}


# --------------------------------------------------------------------------- search hits


async def test_search_hits_never_carry_postings_but_keep_the_stamp_and_parent(repos):
    repo = repos.vectors
    await upsert(
        repo,
        "t1",
        "doc",
        [
            chunk(
                "t1",
                "doc",
                0,
                parent_id="p1",
                identifiers=(
                    (IdentifierOccurrence("sku", "A1", 2),) if postings_supported(repos) else ()
                ),
            )
        ],
        parents=[ParentBlock("p1", "parent text")],
    )

    (hit,) = await repo.search(
        "t1", (1.0, 0.0), embedding_model=MODEL, allowed_classifications=ALL, top_k=5
    )

    assert hit.chunk.terms == {} and hit.chunk.identifiers == ()
    assert hit.chunk.analyzer_version == AV and hit.chunk.parent_id == "p1"
    assert hit.dense_score == hit.score  # dense search: the native score IS the cosine


async def test_the_stored_terms_survive_a_search(repos):
    """Stripping hits must not strip the STORED record (the lexical legs read it later)."""
    if repos.backend != "memory":
        pytest.skip("reads the in-memory store directly; SQL postings are the lexical slice's")
    repo = repos.vectors
    await upsert(repo, "t1", "doc", [chunk("t1", "doc", 0, terms={"alpha": 2, "beta": 1})])

    await repo.search("t1", (1.0, 0.0), embedding_model=MODEL, allowed_classifications=ALL, top_k=5)
    await repo.search("t1", (1.0, 0.0), embedding_model=MODEL, allowed_classifications=ALL, top_k=5)

    stored = repos.vectors._store["t1"]["doc"].chunks[0]
    assert stored.terms == {"alpha": 2, "beta": 1}


# ---------------------------------------------------------------------------- parent blocks


async def test_get_parent_blocks_returns_only_readable_known_keys(repos):
    repo = repos.vectors
    await upsert(
        repo,
        "t1",
        "open",
        [chunk("t1", "open", 0, parent_id="p1")],
        parents=[ParentBlock("p1", "open parent")],
    )
    await upsert(
        repo,
        "t1",
        "secret",
        [chunk("t1", "secret", 0, classification=Classification.RESTRICTED, parent_id="p1")],
        parents=[ParentBlock("p1", "secret parent")],
    )

    found = await repo.get_parent_blocks(
        "t1",
        [("open", "p1"), ("secret", "p1"), ("open", "nope"), ("ghost", "p1")],
        allowed_classifications=LOW,
    )

    # an unreadable document, an unknown parent and an unknown document look the same: absent
    assert found == {("open", "p1"): "open parent"}


async def test_get_parent_blocks_is_tenant_scoped(repos):
    repo = repos.vectors
    await upsert(
        repo,
        "t1",
        "doc",
        [chunk("t1", "doc", 0, parent_id="p1")],
        parents=[ParentBlock("p1", "tenant one")],
    )

    assert await repo.get_parent_blocks("t2", [("doc", "p1")], allowed_classifications=ALL) == {}


async def test_delete_removes_the_parent_blocks(repos):
    repo = repos.vectors
    await upsert(
        repo,
        "t1",
        "doc",
        [chunk("t1", "doc", 0, parent_id="p1")],
        parents=[ParentBlock("p1", "text")],
    )

    await repo.delete_document("t1", "doc")

    assert await repo.get_parent_blocks("t1", [("doc", "p1")], allowed_classifications=ALL) == {}


# ---------------------------------------------------------------------- stale analyzer count


async def test_count_stale_analyzer_counts_readable_searchable_chunks_with_another_stamp(repos):
    repo = repos.vectors
    kw = {"analyzer_version": AV, "embedding_model": MODEL, "embedding_dim": 2}
    await upsert(repo, "t1", "current", [chunk("t1", "current", i) for i in range(2)])
    await upsert(repo, "t1", "old", [chunk("t1", "old", i, analyzer="a1-old") for i in range(3)])
    await upsert(repo, "t1", "unstamped", [chunk("t1", "unstamped", 0, analyzer=None)])
    # another embedding model: not searchable at all, so not "stale analyzer" either
    await upsert(
        repo, "t1", "other-model", [chunk("t1", "other-model", 0, analyzer="a1-old", model="m2")]
    )
    await upsert(
        repo,
        "t1",
        "hidden",
        [chunk("t1", "hidden", 0, analyzer="a1-old", classification=Classification.RESTRICTED)],
    )
    await upsert(repo, "t2", "foreign", [chunk("t2", "foreign", 0, analyzer="a1-old")])

    count = await repo.count_stale_analyzer("t1", allowed_classifications=LOW, **kw)

    assert count == 3 + 1  # 'old' (3) plus the NULL-stamped chunk; hidden/other-model/foreign: 0
    assert await repo.count_stale_analyzer("t1", allowed_classifications=ALL, **kw) == 5


async def test_count_stale_analyzer_is_zero_when_everything_matches(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "doc", [chunk("t1", "doc", 0)])

    assert (
        await repo.count_stale_analyzer(
            "t1",
            analyzer_version=AV,
            embedding_model=MODEL,
            embedding_dim=2,
            allowed_classifications=ALL,
        )
        == 0
    )


# ------------------------------------------------------------------------- list_document_ids


async def test_list_document_ids_orders_by_codepoint_and_pages_with_after(repos):
    repo = repos.vectors
    ids = ["b", "B", "a.b", "a-b", "a_b", "a", "0", "Z"]
    for doc in ids:
        await upsert(repo, "t1", doc, [chunk("t1", doc, 0)])

    first = await repo.list_document_ids("t1", limit=3)
    second = await repo.list_document_ids("t1", after=first[-1], limit=3)
    third = await repo.list_document_ids("t1", after=second[-1], limit=3)

    assert sorted(ids) == ["0", "B", "Z", "a", "a-b", "a.b", "a_b", "b"]
    assert first + second + third == sorted(ids)
    assert await repo.list_document_ids("t1", after="b") == []


async def test_list_document_ids_covers_every_classification_and_only_this_tenant(repos):
    repo = repos.vectors
    await upsert(repo, "t1", "open", [chunk("t1", "open", 0)])
    await upsert(
        repo, "t1", "secret", [chunk("t1", "secret", 0, classification=Classification.RESTRICTED)]
    )
    await upsert(repo, "t2", "foreign", [chunk("t2", "foreign", 0)])

    assert await repo.list_document_ids("t1") == ["open", "secret"]


@pytest.mark.parametrize("limit", [0, -1])
async def test_list_document_ids_with_a_non_positive_limit_is_empty(repos, limit):
    repo = repos.vectors
    await upsert(repo, "t1", "open", [chunk("t1", "open", 0)])

    assert await repo.list_document_ids("t1", limit=limit) == []


async def test_list_document_ids_of_an_unknown_tenant_is_empty(repos):
    assert await repos.vectors.list_document_ids("nobody") == []


# ------------------------------------------------------------------------ misc invariants


def test_chunk_record_stays_constructible_the_old_way():
    old = ChunkRecord(
        tenant_id="t",
        doc_id="d",
        chunk_id="d#00000",
        text="x",
        embedding=(1.0,),
        classification=Classification.PUBLIC,
        embedding_model="m",
    )

    assert (old.analyzer_version, old.term_count, old.parent_id) == (None, None, None)
    assert old.terms == {} and old.identifiers == ()
    assert dataclasses.replace(old, terms={"a": 1}).terms == {"a": 1}
