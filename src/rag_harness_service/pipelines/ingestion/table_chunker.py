"""Table-aware chunking: a row (or a few rows) per chunk, each carrying the table's header.

A markdown pipe table needs a header row and a `|---|` separator line; a CSV document is one table.
Each window of `rows_per_chunk` rows becomes a chunk rendered as header + separator + rows, so a
cell value is always embedded and indexed next to its column names. Consecutive windows are grouped
into parent blocks of at most `parent_max_chars` (`t<table>p<part>`), the text a retrieval stage can
hand to the answer instead of one bare row. A row too long for one chunk is split by the recursive
splitter and every piece repeats the header. Text outside tables goes through the recursive
splitter and has no parent.
"""

import csv
import io
import logging
import re
from dataclasses import dataclass
from typing import Protocol

from rag_harness_service.domain_profile.schema import TableChunkingSpec
from rag_harness_service.models.domain import ParentBlock
from rag_harness_service.pipelines.ingestion.contracts import ChunkDraft, ChunkPlan

logger = logging.getLogger(__name__)

CSV_MEDIA_TYPE = "text/csv"
_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")
_MIN_PIECE_CHARS = 20  # a header longer than the chunk budget still leaves room for a payload


class RecursiveSplitting(Protocol):
    """What the table chunker needs from the recursive chunker (avoids an import cycle)."""

    @property
    def version(self) -> str: ...

    @property
    def chunk_size(self) -> int: ...

    @property
    def chunk_overlap(self) -> int: ...

    def split(
        self, text: str, *, chunk_size: int | None = None, chunk_overlap: int | None = None
    ) -> list[str]: ...

    def plan(self, text: str, *, media_type: str) -> ChunkPlan: ...


@dataclass(frozen=True, slots=True)
class _Table:
    header: str  # header line + separator line, newline-joined
    rows: tuple[str, ...]  # one rendered line per data row


def parse_csv_rows(text: str) -> list[list[str]]:
    """RFC 4180 records via the standard `csv` module: quoted fields may hold commas, `""` and line
    breaks; rows end at LF, CRLF or CR; blank lines are skipped. A quote that never closes takes
    the rest of the text as its field (the module's non-strict behavior)."""
    return [row for row in csv.reader(io.StringIO(text, newline="")) if row]


def _cell(value: str) -> str:
    return " ".join(value.replace("|", "\\|").split())


def _render_row(cells: list[str]) -> str:
    return "| " + " | ".join(_cell(cell) for cell in cells) + " |"


def _csv_table(text: str) -> _Table | None:
    try:
        records = parse_csv_rows(text)
    except csv.Error as exc:
        # E.g. a field over the module's size limit (a stray quote swallowing the rest of a big
        # file). The document is then plain text, as it is without a profile; no content is logged.
        logger.warning(
            "csv not parsed as a table (%s, %d chars); chunking it as plain text",
            type(exc).__name__,
            len(text),
        )
        return None
    if len(records) < 2:
        return None
    header = records[0]
    separator = "| " + " | ".join("---" for _ in header) + " |"
    rows = tuple(
        _render_row(record) for record in records[1:] if any(cell.strip() for cell in record)
    )
    return _Table(header=_render_row(header) + "\n" + separator, rows=rows) if rows else None


def _split_markdown(text: str) -> list[str | _Table]:
    """Alternating plain-text segments and tables, in document order."""
    lines = text.split("\n")
    segments: list[str | _Table] = []
    plain: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        is_header = (
            "|" in line
            and index + 1 < len(lines)
            and _SEPARATOR.match(lines[index + 1]) is not None
        )
        if not is_header:
            plain.append(line)
            index += 1
            continue
        end = index + 2
        while end < len(lines) and "|" in lines[end] and lines[end].strip():
            end += 1
        rows = tuple(row for row in lines[index + 2 : end])
        if plain:
            segments.append("\n".join(plain))
            plain = []
        segments.append(_Table(header=lines[index] + "\n" + lines[index + 1], rows=rows))
        index = end
    if plain:
        segments.append("\n".join(plain))
    return segments


class TableAwareChunker:
    def __init__(self, recursive: RecursiveSplitting, spec: TableChunkingSpec) -> None:
        self._recursive = recursive
        self._spec = spec

    @property
    def version(self) -> str:
        return self._recursive.version

    def plan(self, text: str, *, media_type: str) -> ChunkPlan:
        segments: list[str | _Table]
        if media_type == CSV_MEDIA_TYPE and "csv" in self._spec.formats:
            table = _csv_table(text)
            segments = [table] if table is not None else [text]
        elif media_type != CSV_MEDIA_TYPE and "markdown" in self._spec.formats:
            segments = _split_markdown(text)
        else:
            segments = [text]
        chunks: list[ChunkDraft] = []
        parents: list[ParentBlock] = []
        table_index = 0
        for segment in segments:
            if isinstance(segment, str):
                chunks.extend(
                    ChunkDraft(piece) for piece in self._recursive.split(segment) if piece.strip()
                )
                continue
            self._chunk_table(segment, table_index, chunks, parents)
            table_index += 1
        return ChunkPlan(chunks=tuple(chunks), parents=tuple(parents))

    def _chunk_table(
        self, table: _Table, table_index: int, chunks: list[ChunkDraft], parents: list[ParentBlock]
    ) -> None:
        rows_per_chunk = self._spec.rows_per_chunk
        parent_max = self._spec.parent_max_chars
        chunk_size = self._recursive.chunk_size
        part = 0
        open_rows: list[str] = []  # row blocks accumulated for the parent being built
        open_chunks: list[int] = []  # indexes into `chunks` waiting for that parent's id

        def parent_text(rows: list[str]) -> str:
            return table.header + "\n" + "\n".join(rows)

        def close_parent() -> None:
            nonlocal part
            if not open_chunks:
                return
            parent_id = f"t{table_index:03d}p{part:03d}"
            parents.append(ParentBlock(parent_id, parent_text(open_rows)[:parent_max]))
            for position in open_chunks:
                chunks[position] = ChunkDraft(
                    chunks[position].text, parent_id, chunks[position].metadata
                )
            part += 1
            open_rows.clear()
            open_chunks.clear()

        def add(chunk_body: str, row_block: str, metadata: dict[str, str]) -> None:
            if open_chunks and len(parent_text([*open_rows, row_block])) > parent_max:
                close_parent()
            chunks.append(ChunkDraft(chunk_body, None, metadata))
            open_chunks.append(len(chunks) - 1)
            open_rows.append(row_block)

        def add_piece(chunk_body: str, metadata: dict[str, str]) -> None:
            # A piece of an oversize row already carries the header: it is its own parent.
            nonlocal part
            close_parent()
            parent_id = f"t{table_index:03d}p{part:03d}"
            parents.append(ParentBlock(parent_id, chunk_body[:parent_max]))
            chunks.append(ChunkDraft(chunk_body, parent_id, metadata))
            part += 1

        rows = [row for row in table.rows if row.strip().strip("|").strip()]
        start = 0
        while start < len(rows):
            window = rows[start : start + rows_per_chunk]
            metadata = {"table_index": str(table_index), "row_start": str(start + 1)}
            rendered = table.header + "\n" + "\n".join(window)
            if len(rendered) <= chunk_size:
                add(rendered, "\n".join(window), metadata)
            else:
                for offset, row in enumerate(window):
                    row_meta = {**metadata, "row_start": str(start + offset + 1)}
                    single = table.header + "\n" + row
                    if len(single) <= chunk_size:
                        add(single, row, row_meta)
                        continue
                    budget = max(chunk_size - len(table.header) - 1, _MIN_PIECE_CHARS)
                    overlap = min(self._recursive.chunk_overlap, budget // 2)
                    for piece in self._recursive.split(
                        row, chunk_size=budget, chunk_overlap=overlap
                    ):
                        add_piece(table.header + "\n" + piece, row_meta)
            start += rows_per_chunk
        close_parent()
