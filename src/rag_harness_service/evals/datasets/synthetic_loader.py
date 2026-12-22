"""Loader for the synthetic / fixture on-disk format written by `evals/synthetic/generator.py`
(this reads what the generator writes; the generator docstring is the source of truth).

The directory (`root`) holds, UTF-8, one JSON object per line:
- `documents.jsonl`  doc_id, tenant_key, title, text, classification (the level at ingest, before
                     lifecycle), owner, media_type, render. Includes docs a lifecycle event deletes.
                     CorpusDoc.text is the file's `text` as written (the generator already embeds
                     the title where it wants it); `title` is kept in CorpusDoc.title.
- `facts.jsonl`      fact_id, tenant_key, ..., doc_id. Not part of LoadedDataset; read for the hash
                     and cross-checks (unique fact ids, doc_id in the corpus).
- `questions.jsonl`  query_id, text, split, tags, asker {tenant_key, clearance, user_id}, qrels
                     {doc_id: grade} (empty for refusals), hidden_doc_ids, fact_id (null for
                     `absent`), expected {kind value|refusal, values, check_family, distractors};
                     for a refusal `values` are the hidden values that must NOT appear (may be
                     empty).
                     A split is the set of questions whose `split` equals it, in file order.
- `lifecycle.jsonl`  seq, action reclassify|delete, tenant_key, doc_id, classification|null.
                     Dataset-wide, applied in `seq` order; `seq` unique; tenant equals the doc's.
- `manifest.json`    a JSON object whose `files` maps each of the four files above to its sha256
                     (verified; a mismatch is refused) and whose `counts` (documents, facts,
                     questions, lifecycle) must equal the rows read. A `name`, if present, must
                     equal the spec name.
`LoadedDataset.sha256` hashes the byte contents of documents, facts, questions, lifecycle and
manifest, in that order (it is split-independent: one dataset, one hash). Strings are NUL-stripped.
Any violation is a DatasetFormatError naming the file; nothing is repaired or remapped."""

import json
from pathlib import Path
from typing import Any

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.evals.datasets.beir import (
    DatasetFormatError,
    check_doc_ids,
    hash_files,
    id_field,
    read_jsonl,
    require_split,
    text_field,
)
from rag_harness_service.evals.datasets.model import (
    Asker,
    CorpusDoc,
    DatasetSpec,
    EvalQuery,
    ExpectedAnswer,
    LifecycleEvent,
    LoadedDataset,
)


def _classification(value: object, path: Path) -> Classification:
    try:
        return Classification(value)
    except ValueError as error:
        raise DatasetFormatError(f"{path}: unknown classification {value!r}") from error


def _string_list(row: dict[str, Any], key: str, path: Path) -> list[str]:
    value = row.get(key, [])
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise DatasetFormatError(f"{path}: {key!r} must be a list of strings")
    return [text_field({key: item}, key, path) for item in value]


def _expected(row: dict[str, Any], path: Path) -> ExpectedAnswer | None:
    raw = row.get("expected")
    if raw is None:
        return None
    if not isinstance(raw, dict) or raw.get("kind") not in ("value", "refusal"):
        raise DatasetFormatError(f"{path}: expected.kind must be 'value' or 'refusal'")
    values = _string_list(raw, "values", path)
    # For a refusal, `values` are the hidden values that must NOT appear in the answer.
    if raw["kind"] == "value" and not values:
        raise DatasetFormatError(f"{path}: a 'value' answer needs values")
    return ExpectedAnswer(
        kind=raw["kind"],
        values=tuple(values),
        check_family=text_field(raw, "check_family", path, required=False) or "exact_value",
        distractors=tuple(_string_list(raw, "distractors", path)),
    )


def _asker(row: dict[str, Any], path: Path) -> Asker:
    raw = row.get("asker")
    if raw is None:
        return Asker()
    if not isinstance(raw, dict):
        raise DatasetFormatError(f"{path}: asker must be an object")
    defaults = Asker()
    return Asker(
        tenant_key=text_field(raw, "tenant_key", path, required=False) or defaults.tenant_key,
        clearance=_classification(raw.get("clearance", defaults.clearance), path),
        user_id=text_field(raw, "user_id", path, required=False) or defaults.user_id,
    )


def _lifecycle(root: Path, docs: dict[str, CorpusDoc]) -> list[LifecycleEvent]:
    path = root / "lifecycle.jsonl"
    events: list[LifecycleEvent] = []
    for row in read_jsonl(path):
        seq = row.get("seq")
        if isinstance(seq, bool) or not isinstance(seq, int):
            raise DatasetFormatError(f"{path}: seq must be an integer")
        action = row.get("action")
        if action not in ("reclassify", "delete"):
            raise DatasetFormatError(f"{path}: action must be 'reclassify' or 'delete'")
        doc_id = id_field(row, "doc_id", path)
        doc = docs.get(doc_id)
        if doc is None:
            raise DatasetFormatError(f"{path}: seq {seq} names unknown doc {doc_id!r}")
        tenant_key = text_field(row, "tenant_key", path)
        if tenant_key != doc.tenant_key:
            raise DatasetFormatError(f"{path}: seq {seq} tenant does not match doc {doc_id!r}")
        classification = row.get("classification")
        try:
            events.append(
                LifecycleEvent(
                    seq=seq,
                    action=action,
                    tenant_key=tenant_key,
                    doc_id=doc_id,
                    classification=(
                        None if classification is None else _classification(classification, path)
                    ),
                )
            )
        except ValueError as error:
            raise DatasetFormatError(f"{path}: seq {seq}: {error}") from error
    if len({event.seq for event in events}) != len(events):
        raise DatasetFormatError(f"{path}: seq values must be unique")
    return sorted(events, key=lambda event: event.seq)


FILES = ("documents.jsonl", "facts.jsonl", "questions.jsonl", "lifecycle.jsonl")
HASH_ORDER = (*FILES, "manifest.json")


def _manifest(spec: DatasetSpec, root: Path, counts: dict[str, int]) -> None:
    """Verify manifest.json: object shape, name, per-file sha256 and row counts."""
    path = root / "manifest.json"
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise DatasetFormatError(f"cannot read {path}: {error}") from error
    if not isinstance(manifest, dict):
        raise DatasetFormatError(f"{path} must be a JSON object")
    if "name" in manifest and manifest["name"] != spec.name:
        raise DatasetFormatError(f"{path} is for {manifest['name']!r}, not {spec.name!r}")
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise DatasetFormatError(f"{path}: 'files' must map file names to sha256")
    for name in FILES:
        actual = hash_files([root / name])
        if files.get(name) != actual:
            raise DatasetFormatError(f"{path}: sha256 of {name} does not match the manifest")
    declared = manifest.get("counts")
    if not isinstance(declared, dict):
        raise DatasetFormatError(f"{path}: 'counts' must be an object")
    for key, count in counts.items():
        if declared.get(key) != count:
            raise DatasetFormatError(
                f"{path}: counts.{key} is {declared.get(key)!r}, the file has {count}"
            )


def _corpus(root: Path) -> dict[str, CorpusDoc]:
    path = root / "documents.jsonl"
    rows = read_jsonl(path)
    doc_ids = [id_field(row, "doc_id", path) for row in rows]
    check_doc_ids(doc_ids, path)
    docs: dict[str, CorpusDoc] = {}
    for doc_id, row in zip(doc_ids, rows, strict=True):
        try:
            docs[doc_id] = CorpusDoc(
                doc_id=doc_id,
                title=text_field(row, "title", path, required=False),
                text=text_field(row, "text", path, required=False),
                tenant_key=text_field(row, "tenant_key", path),
                classification=_classification(row.get("classification"), path),
                owner=text_field(row, "owner", path),
                media_type=text_field(row, "media_type", path, required=False) or "text/plain",
            )
        except DatasetFormatError:
            raise
        except ValueError as error:
            raise DatasetFormatError(f"{path}: doc {doc_id!r}: {error}") from error
    return docs


def _fact_ids(root: Path, docs: dict[str, CorpusDoc]) -> set[str]:
    path = root / "facts.jsonl"
    fact_ids: set[str] = set()
    for row in read_jsonl(path):
        fact_id = id_field(row, "fact_id", path)
        if fact_id in fact_ids:
            raise DatasetFormatError(f"{path}: duplicate fact_id {fact_id!r}")
        fact_ids.add(fact_id)
        if id_field(row, "doc_id", path) not in docs:
            raise DatasetFormatError(f"{path}: fact {fact_id!r} names an unknown doc")
    return fact_ids


def _qrels(row: dict[str, Any], docs: dict[str, CorpusDoc], path: Path) -> dict[str, int]:
    raw = row.get("qrels", {})
    if not isinstance(raw, dict):
        raise DatasetFormatError(f"{path}: qrels must be an object")
    for doc_id, grade in raw.items():
        if doc_id not in docs:
            raise DatasetFormatError(f"{path}: qrels name unknown doc {doc_id!r}")
        if isinstance(grade, bool) or not isinstance(grade, int):
            raise DatasetFormatError(f"{path}: qrels grade of {doc_id!r} must be an integer")
    return dict(raw)


class SyntheticLoader:
    def load(self, spec: DatasetSpec, *, split: str, root: Path) -> LoadedDataset:
        require_split(spec, split)
        docs = _corpus(root)
        fact_ids = _fact_ids(root, docs)
        questions_path = root / "questions.jsonl"

        queries: list[EvalQuery] = []
        seen: set[str] = set()
        question_count = 0
        for row in read_jsonl(questions_path):
            question_count += 1
            row_split = text_field(row, "split", questions_path)
            if row_split not in spec.splits:
                raise DatasetFormatError(f"{questions_path}: unknown split {row_split!r}")
            query_id = id_field(row, "query_id", questions_path)
            if query_id in seen:
                raise DatasetFormatError(f"{questions_path}: duplicate query_id {query_id!r}")
            seen.add(query_id)
            fact_id = row.get("fact_id")
            if fact_id is not None and fact_id not in fact_ids:
                raise DatasetFormatError(f"{questions_path}: {query_id!r} names an unknown fact")
            hidden = _string_list(row, "hidden_doc_ids", questions_path)
            if any(doc_id not in docs for doc_id in hidden):
                raise DatasetFormatError(f"{questions_path}: {query_id!r} hides an unknown doc")
            query = EvalQuery(
                query_id=query_id,
                text=text_field(row, "text", questions_path),
                asker=_asker(row, questions_path),
                qrels=_qrels(row, docs, questions_path),
                hidden_doc_ids=frozenset(hidden),
                tags=frozenset(_string_list(row, "tags", questions_path)),
                expected=_expected(row, questions_path),
            )
            if row_split == split:  # every row is validated; only this split is returned
                queries.append(query)
        lifecycle = _lifecycle(root, docs)
        _manifest(
            spec,
            root,
            {
                "documents": len(docs),
                "facts": len(fact_ids),
                "questions": question_count,
                "lifecycle": len(lifecycle),
            },
        )
        return LoadedDataset(
            spec=spec,
            split=split,
            sha256=hash_files([root / name for name in HASH_ORDER]),
            corpus=list(docs.values()),
            queries=queries,
            lifecycle=lifecycle,
        )
