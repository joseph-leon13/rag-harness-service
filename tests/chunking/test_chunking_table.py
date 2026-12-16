"""The table chunker: header repeated per chunk, parent blocks, CSV parsing, fallbacks."""

import csv
import logging
import re

import pytest

from rag_harness_service.domain_profile.schema import TableChunkingSpec
from rag_harness_service.models.domain import PARENT_ID_RE
from rag_harness_service.pipelines.ingestion.chunkers import RecursiveChunker
from rag_harness_service.pipelines.ingestion.contracts import ChunkPlan
from rag_harness_service.pipelines.ingestion.table_chunker import TableAwareChunker, parse_csv_rows

HEADER = "| attribute | value | unit |"
SEPARATOR = "| --- | --- | --- |"
TABLE = "\n".join([HEADER, SEPARATOR] + [f"| attr{n} | {n * 11}.5 | kg |" for n in range(1, 13)])


def chunker(*, size: int = 1000, rows: int = 1, parent_max: int = 4000, formats=None):
    spec = TableChunkingSpec(
        rows_per_chunk=rows,
        parent_max_chars=parent_max,
        **({"formats": formats} if formats else {}),
    )
    return TableAwareChunker(RecursiveChunker(chunk_size=size, chunk_overlap=20, version="v"), spec)


def assert_parents_consistent(plan: ChunkPlan, parent_max: int) -> None:
    by_id = {parent.parent_id: parent for parent in plan.parents}
    assert len(by_id) == len(plan.parents)
    for parent in plan.parents:
        assert PARENT_ID_RE.fullmatch(parent.parent_id)
        assert len(parent.text) <= parent_max
    for draft in plan.chunks:
        assert draft.parent_id is None or draft.parent_id in by_id
    referenced = {draft.parent_id for draft in plan.chunks}
    assert set(by_id) <= referenced  # no orphan parent


def test_every_row_chunk_repeats_the_header_and_separator() -> None:
    plan = chunker().plan(TABLE, media_type="text/markdown")

    assert len(plan.chunks) == 12
    for draft in plan.chunks:
        assert draft.text.startswith(f"{HEADER}\n{SEPARATOR}\n")
        assert draft.text.count("\n") == 2  # header, separator, ONE row
    assert plan.chunks[2].text.endswith("| attr3 | 33.5 | kg |")


def test_rows_per_chunk_groups_rows_under_one_header() -> None:
    plan = chunker(rows=5).plan(TABLE, media_type="text/markdown")

    assert [draft.text.count("\n") - 1 for draft in plan.chunks] == [5, 5, 2]
    assert all(draft.text.startswith(HEADER) for draft in plan.chunks)


def test_parents_group_consecutive_rows_and_respect_the_cap() -> None:
    plan = chunker(parent_max=200).plan(TABLE, media_type="text/markdown")

    assert len(plan.parents) > 1
    assert_parents_consistent(plan, 200)
    assert [parent.parent_id for parent in plan.parents][:2] == ["t000p000", "t000p001"]
    first = plan.parents[0]
    members = [d.text.split("\n")[-1] for d in plan.chunks if d.parent_id == first.parent_id]
    assert all(row in first.text for row in members)
    assert first.text.startswith(f"{HEADER}\n{SEPARATOR}\n")
    # consecutive windows share a parent, in order
    ids = [d.parent_id for d in plan.chunks]
    assert ids == sorted(ids)


def test_a_roomy_cap_puts_the_whole_table_in_one_parent() -> None:
    plan = chunker(parent_max=4000).plan(TABLE, media_type="text/markdown")

    assert [parent.parent_id for parent in plan.parents] == ["t000p000"]
    assert plan.parents[0].text == TABLE


def test_an_oversize_row_is_split_with_the_header_repeated_on_every_piece() -> None:
    long_cell = " ".join(f"word{n}" for n in range(200))
    text = f"{HEADER}\n{SEPARATOR}\n| a | b | c |\n| big | {long_cell} | x |\n| z | 1 | u |"
    plan = chunker(size=300, parent_max=500).plan(text, media_type="text/markdown")

    pieces = [d for d in plan.chunks if "word" in d.text]
    assert len(pieces) > 2
    for draft in plan.chunks:
        assert draft.text.startswith(f"{HEADER}\n{SEPARATOR}\n")
    assert all(len(d.text) <= 300 for d in plan.chunks)
    assert len({d.parent_id for d in pieces}) == len(pieces)  # each piece is its own parent
    assert_parents_consistent(plan, 500)
    assert " ".join(re.findall(r"word\d+", "".join(d.text for d in pieces))).count("word") >= 200


def test_text_around_tables_uses_the_recursive_splitter_and_has_no_parent() -> None:
    text = f"# Title\n\nIntro paragraph.\n\n{TABLE}\n\nClosing words."
    plan = chunker(rows=6).plan(text, media_type="text/markdown")

    texts = [d.text for d in plan.chunks]
    assert texts[0].startswith("# Title") and "Intro paragraph." in texts[0]
    assert texts[-1] == "Closing words."
    assert plan.chunks[0].parent_id is None and plan.chunks[-1].parent_id is None
    assert_parents_consistent(plan, 4000)
    assert len(plan.parents) == 1


def test_two_tables_get_their_own_parent_namespaces() -> None:
    other = "| k | v |\n|---|---|\n| a | 1 |\n| b | 2 |"
    plan = chunker().plan(f"{TABLE}\n\nBetween.\n\n{other}", media_type="text/plain")

    ids = [parent.parent_id for parent in plan.parents]
    assert ids == ["t000p000", "t001p000"]
    second = [d for d in plan.chunks if d.parent_id == "t001p000"]
    assert [d.text for d in second] == [
        "| k | v |\n|---|---|\n| a | 1 |",
        "| k | v |\n|---|---|\n| b | 2 |",
    ]


def test_without_a_separator_line_it_is_not_a_table() -> None:
    text = "| a | b |\n| 1 | 2 |\n| 3 | 4 |"
    plan = chunker().plan(text, media_type="text/markdown")

    assert [d.text for d in plan.chunks] == [text]
    assert plan.parents == ()


def test_prose_is_chunked_exactly_like_the_recursive_chunker() -> None:
    prose = "Alpha beta gamma. " * 120
    recursive = RecursiveChunker(chunk_size=1000, chunk_overlap=20, version="v")

    assert chunker().plan(prose, media_type="text/plain") == recursive.plan(
        prose, media_type="text/plain"
    )


def test_markdown_tables_can_be_switched_off() -> None:
    plan = chunker(formats=["csv"]).plan(TABLE, media_type="text/markdown")

    assert plan.parents == ()
    assert len(plan.chunks) == 1


CSV = 'name,notes,qty\r\n"Widget, large","line one\nline two ""quoted""",5\r\nBolt,plain,7\r\n'


def test_csv_with_quoted_commas_newlines_and_quotes_parses() -> None:
    assert parse_csv_rows(CSV) == [
        ["name", "notes", "qty"],
        ["Widget, large", 'line one\nline two "quoted"', "5"],
        ["Bolt", "plain", "7"],
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a,b\n\n\nc,d", [["a", "b"], ["c", "d"]]),  # blank lines skipped
        ("a,b\r\nc,d\r\n", [["a", "b"], ["c", "d"]]),  # CRLF and trailing newline
        ('a,"",c\n', [["a", "", "c"]]),  # an empty quoted cell is a cell
        ("a,b,\n", [["a", "b", ""]]),  # trailing comma is an empty cell
        ('a,"never closed\nx,y', [["a", "never closed\nx,y"]]),  # unterminated quote
        ("", []),
    ],
)
def test_csv_edge_cases(text: str, expected: list[list[str]]) -> None:
    assert parse_csv_rows(text) == expected


def test_csv_becomes_one_table_with_a_repeated_header() -> None:
    plan = chunker().plan(CSV, media_type="text/csv")

    assert len(plan.chunks) == 2
    assert plan.chunks[0].text == (
        "| name | notes | qty |\n| --- | --- | --- |\n"
        '| Widget, large | line one line two "quoted" | 5 |'
    )
    assert plan.chunks[1].text.endswith("| Bolt | plain | 7 |")
    assert all(d.text.startswith("| name | notes | qty |") for d in plan.chunks)
    assert_parents_consistent(plan, 4000)


def test_csv_pipes_in_a_cell_are_escaped() -> None:
    plan = chunker().plan("a,b\nx|y,2\n", media_type="text/csv")

    assert plan.chunks[0].text.endswith("| x\\|y | 2 |")


@pytest.mark.parametrize("text", ["only,a,header\n", "", "\n\n"])
def test_a_csv_without_data_rows_falls_back_to_the_recursive_splitter(text: str) -> None:
    plan = chunker().plan(text, media_type="text/csv")

    assert plan.parents == ()
    assert all(d.parent_id is None for d in plan.chunks)
    assert [d.text for d in plan.chunks] == ([text.strip()] if text.strip() else [])


OVERSIZE_FIELD_CSV = (
    'a,b\n"' + "secretword " * 14000 + '",1\n'
)  # one quoted field over 131072 chars


def test_a_csv_field_over_the_parser_limit_is_chunked_as_plain_text(caplog) -> None:
    with pytest.raises(csv.Error):
        parse_csv_rows(OVERSIZE_FIELD_CSV)

    with caplog.at_level(logging.WARNING):
        plan = chunker().plan(OVERSIZE_FIELD_CSV, media_type="text/csv")

    assert plan.parents == () and len(plan.chunks) > 1
    assert all(d.parent_id is None and not d.text.startswith("| a |") for d in plan.chunks)
    assert "".join(d.text for d in plan.chunks).count("secretword") >= 14000 - 40  # overlap only
    assert "not parsed as a table" in caplog.text and "secretword" not in caplog.text
