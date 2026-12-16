"""BEIR-format loader (slice E2) and the file readers the synthetic loader shares.

Semantics follow BEIR's `GenericDataLoader` exactly:
- `corpus.jsonl` lines are `{_id, title, text}`; `queries.jsonl` lines are `{_id, text}`.
- `qrels/<split>.tsv` is tab-separated; the first row is skipped unconditionally (the header);
  the columns are query-id, corpus-id, score with `int(score)`.
- Queries are filtered to those that appear in the qrels of the split.

Additions the spec requires: every string is passed through `strip_nul`; a doc id that does not
match `DOC_ID_RE` fails the load, listing the offenders (nothing is remapped); the document text is
`title + "\\n\\n" + text` (the title is omitted when empty); `sha256` is the hash of the corpus,
queries and qrels file bytes, in that order. Nothing here executes archive content: it parses JSON
and TSV only.

Deviations from `GenericDataLoader`, on purpose: a qrels query with no line in `queries.jsonl` fails
loudly (BEIR raises a bare KeyError); a duplicate id fails loudly (BEIR keeps the last one)."""

import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Final

from rag_harness_service.core.text import strip_nul
from rag_harness_service.evals.datasets.model import (
    CorpusDoc,
    DatasetSpec,
    EvalQuery,
    LoadedDataset,
)
from rag_harness_service.models.domain import DOC_ID_RE

OFFENDERS_SHOWN: Final = 10


class DatasetFormatError(ValueError):
    """A dataset file that does not follow its format; the message names the file and line."""


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """One JSON object per non-blank line; any other shape is a DatasetFormatError."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise DatasetFormatError(f"cannot read {path}: {error}") from error
    except UnicodeDecodeError as error:
        raise DatasetFormatError(f"{path} is not UTF-8: {error}") from error
    rows: list[dict[str, Any]] = []
    # split on LF only: str.splitlines() also splits on U+2028, U+2029 and U+0085, which
    # json.dumps(ensure_ascii=False) writes raw inside a string
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise DatasetFormatError(f"{path}:{number} is not valid JSON: {error}") from error
        if not isinstance(row, dict):
            raise DatasetFormatError(f"{path}:{number} must be a JSON object")
        rows.append(row)
    return rows


def text_field(row: dict[str, Any], key: str, path: Path, *, required: bool = True) -> str:
    """A string field of a row, NUL-stripped. A missing optional field is the empty string."""
    value = row.get(key)
    if value is None:
        if required:
            raise DatasetFormatError(f"{path}: a row has no {key!r}: {row!r:.120}")
        return ""
    if not isinstance(value, str):
        raise DatasetFormatError(f"{path}: {key!r} must be a string: {row!r:.120}")
    return strip_nul(value)


def id_field(row: dict[str, Any], key: str, path: Path) -> str:
    """An id field: a string, or an int (some corpora write numeric ids), as a string."""
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise DatasetFormatError(f"{path}: a row has no usable {key!r}: {row!r:.120}")
    return strip_nul(str(value))


def check_doc_ids(doc_ids: Iterable[str], path: Path) -> None:
    """Fail loudly on duplicates and on ids outside DOC_ID_RE; never remap."""
    seen: set[str] = set()
    duplicates: list[str] = []
    offenders: list[str] = []
    for doc_id in doc_ids:
        if doc_id in seen:
            duplicates.append(doc_id)
        seen.add(doc_id)
        if not DOC_ID_RE.fullmatch(doc_id):
            offenders.append(doc_id)
    if offenders:
        shown = ", ".join(repr(item) for item in offenders[:OFFENDERS_SHOWN])
        more = len(offenders) - OFFENDERS_SHOWN
        raise DatasetFormatError(
            f"{path}: {len(offenders)} doc id(s) do not match {DOC_ID_RE.pattern}: {shown}"
            + (f" and {more} more" if more > 0 else "")
        )
    if duplicates:
        raise DatasetFormatError(f"{path}: duplicate doc ids, first {duplicates[0]!r}")


def read_qrels(path: Path) -> dict[str, dict[str, int]]:
    """`query-id<TAB>corpus-id<TAB>score`; the header row is skipped unconditionally."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise DatasetFormatError(f"cannot read {path}: {error}") from error
    except UnicodeDecodeError as error:
        raise DatasetFormatError(f"{path} is not UTF-8: {error}") from error
    qrels: dict[str, dict[str, int]] = {}
    for number, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue
        columns = line.split("\t")
        if len(columns) != 3:
            raise DatasetFormatError(f"{path}:{number} needs 3 tab-separated columns")
        try:
            score = int(columns[2])
        except ValueError as error:
            raise DatasetFormatError(f"{path}:{number} score is not an integer") from error
        qrels.setdefault(strip_nul(columns[0]), {})[strip_nul(columns[1])] = score
    return qrels


def hash_files(paths: Sequence[Path]) -> str:
    """sha256 over the bytes of the files, in the order given."""
    digest = hashlib.sha256()
    for path in paths:
        try:
            digest.update(path.read_bytes())
        except OSError as error:
            raise DatasetFormatError(f"cannot read {path}: {error}") from error
    return digest.hexdigest()


def require_split(spec: DatasetSpec, split: str) -> None:
    if split not in spec.splits:
        raise ValueError(f"dataset {spec.name} has no split {split!r}; it has {spec.splits}")


def document_text(title: str, text: str) -> str:
    return f"{title}\n\n{text}" if title else text


def _corpus_doc(doc_id: str, row: dict[str, Any], path: Path) -> CorpusDoc:
    title = text_field(row, "title", path, required=False)
    body = text_field(row, "text", path, required=False)
    return CorpusDoc(doc_id=doc_id, title=title, text=document_text(title, body))


class BeirLoader:
    def load(self, spec: DatasetSpec, *, split: str, root: Path) -> LoadedDataset:
        require_split(spec, split)
        corpus_path = root / "corpus.jsonl"
        queries_path = root / "queries.jsonl"
        qrels_path = root / "qrels" / f"{split}.tsv"

        corpus_rows = read_jsonl(corpus_path)
        doc_ids = [id_field(row, "_id", corpus_path) for row in corpus_rows]
        check_doc_ids(doc_ids, corpus_path)
        corpus = [
            _corpus_doc(doc_id, row, corpus_path)
            for doc_id, row in zip(doc_ids, corpus_rows, strict=True)
        ]

        query_texts: dict[str, str] = {}
        for row in read_jsonl(queries_path):
            query_id = id_field(row, "_id", queries_path)
            if query_id in query_texts:
                raise DatasetFormatError(f"{queries_path}: duplicate query id {query_id!r}")
            query_texts[query_id] = text_field(row, "text", queries_path)

        qrels = read_qrels(qrels_path)
        missing = [query_id for query_id in qrels if query_id not in query_texts]
        if missing:
            raise DatasetFormatError(
                f"{qrels_path}: {len(missing)} query id(s) are not in {queries_path.name}, "
                f"first {missing[0]!r}"
            )
        queries = [
            EvalQuery(query_id=query_id, text=text, qrels=qrels[query_id])
            for query_id, text in query_texts.items()
            if query_id in qrels
        ]
        return LoadedDataset(
            spec=spec,
            split=split,
            sha256=hash_files([corpus_path, queries_path, qrels_path]),
            corpus=corpus,
            queries=queries,
        )
