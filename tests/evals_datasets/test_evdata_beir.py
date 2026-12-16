"""BEIR loader semantics, built in a temp directory: header skipped, queries filtered to the qrels,
NUL stripped, ids validated, hash order fixed."""

import hashlib
import json
from pathlib import Path

import pytest

from rag_harness_service.evals.datasets.beir import BeirLoader, DatasetFormatError
from rag_harness_service.evals.datasets.model import DatasetSpec, LoadedDataset

SPEC = DatasetSpec(
    name="toy",
    version="1",
    kind="beir",
    source_url=None,
    md5=None,
    license="test",
    default_profile="default",
    splits=("train", "test"),
    decision_split="test",
    tuning_split="train",
)
HEADER = "query-id\tcorpus-id\tscore\n"


def write_beir(
    root: Path,
    *,
    corpus: list[dict] | None = None,
    queries: list[dict] | None = None,
    qrels: str | None = None,
    split: str = "test",
) -> Path:
    (root / "qrels").mkdir(parents=True, exist_ok=True)
    corpus = corpus if corpus is not None else [{"_id": "d1", "title": "T", "text": "body"}]
    queries = queries if queries is not None else [{"_id": "q1", "text": "what"}]
    (root / "corpus.jsonl").write_text("\n".join(json.dumps(r) for r in corpus) + "\n")
    (root / "queries.jsonl").write_text("\n".join(json.dumps(r) for r in queries) + "\n")
    (root / "qrels" / f"{split}.tsv").write_text(HEADER + "q1\td1\t1\n" if qrels is None else qrels)
    return root


def load(root: Path, split: str = "test") -> LoadedDataset:
    return BeirLoader().load(SPEC, split=split, root=root)


def test_unicode_line_separators_inside_a_document_survive_the_loader(tmp_path: Path) -> None:
    # json.dumps(ensure_ascii=False) writes U+2028, U+2029 and U+0085 raw; they are not newlines
    text = "one two\u0085three four"
    root = write_beir(tmp_path, corpus=[{"_id": "d1", "title": "T", "text": text}])
    (root / "corpus.jsonl").write_text(
        json.dumps({"_id": "d1", "title": "T", "text": text}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    loaded = load(root)

    assert [d.text.endswith(text) for d in loaded.corpus] == [True]


def test_the_header_row_is_skipped_unconditionally(tmp_path: Path) -> None:
    # The first row is data-shaped: BEIR still treats it as the header and drops it.
    root = write_beir(tmp_path, qrels="q1\td1\t1\nq1\td2\t1\n")
    assert [dict(q.qrels) for q in load(root).queries] == [{"d2": 1}]


def test_queries_without_qrels_are_dropped(tmp_path: Path) -> None:
    root = write_beir(
        tmp_path,
        queries=[
            {"_id": "q1", "text": "a"},
            {"_id": "q2", "text": "b"},
            {"_id": "q3", "text": "c"},
        ],
        qrels=HEADER + "q3\td1\t1\nq1\td1\t2\n",
    )
    loaded = load(root)
    assert [q.query_id for q in loaded.queries] == ["q1", "q3"]  # queries.jsonl order
    assert loaded.queries[0].qrels == {"d1": 2}


def test_score_is_an_int_and_graded_levels_survive(tmp_path: Path) -> None:
    root = write_beir(tmp_path, qrels=HEADER + "q1\td1\t2\nq1\td2\t0\n")
    assert dict(load(root).queries[0].qrels) == {"d1": 2, "d2": 0}


def test_nul_is_stripped_from_every_text_field(tmp_path: Path) -> None:
    root = write_beir(
        tmp_path,
        corpus=[{"_id": "d1", "title": "ti\x00tle", "text": "bo\x00dy"}],
        queries=[{"_id": "q1", "text": "wh\x00at"}],
    )
    loaded = load(root)
    assert loaded.corpus[0].title == "title"
    assert loaded.corpus[0].text == "title\n\nbody"
    assert loaded.queries[0].text == "what"
    assert "\x00" not in repr(loaded)


def test_the_title_is_omitted_from_the_text_when_empty(tmp_path: Path) -> None:
    root = write_beir(
        tmp_path,
        corpus=[
            {"_id": "d1", "title": "", "text": "only body"},
            {"_id": "d2", "text": "no title key"},
            {"_id": "d3", "title": "T", "text": ""},
        ],
    )
    assert [d.text for d in load(root).corpus] == ["only body", "no title key", "T\n\n"]


def test_a_bad_doc_id_fails_loudly_and_lists_the_offenders(tmp_path: Path) -> None:
    root = write_beir(
        tmp_path,
        corpus=[
            {"_id": "good", "text": "x"},
            {"_id": "bad id", "text": "x"},
            {"_id": "../evil", "text": "x"},
            {"_id": "", "text": "x"},
        ],
    )
    with pytest.raises(DatasetFormatError) as raised:
        load(root)
    message = str(raised.value)
    assert "3 doc id(s)" in message
    assert "'bad id'" in message and "'../evil'" in message


def test_a_duplicate_doc_id_fails(tmp_path: Path) -> None:
    root = write_beir(tmp_path, corpus=[{"_id": "d1", "text": "a"}, {"_id": "d1", "text": "b"}])
    with pytest.raises(DatasetFormatError, match="duplicate doc ids"):
        load(root)


def test_a_qrels_query_missing_from_queries_fails(tmp_path: Path) -> None:
    root = write_beir(tmp_path, qrels=HEADER + "ghost\td1\t1\n")
    with pytest.raises(DatasetFormatError, match="ghost"):
        load(root)


@pytest.mark.parametrize(
    "qrels",
    [HEADER + "q1\td1\n", HEADER + "q1\td1\tmany\n", HEADER + "q1\td1\t1\textra\n"],
    ids=["2cols", "not-a-number", "4cols"],
)
def test_malformed_qrels_rows_fail_with_the_line_number(tmp_path: Path, qrels: str) -> None:
    root = write_beir(tmp_path, qrels=qrels)
    with pytest.raises(DatasetFormatError, match=r"test\.tsv:2"):
        load(root)


def test_malformed_json_and_non_objects_fail(tmp_path: Path) -> None:
    root = write_beir(tmp_path)
    (root / "corpus.jsonl").write_text('{"_id": "d1"}\n{broken\n')
    with pytest.raises(DatasetFormatError, match=r"corpus\.jsonl:2"):
        load(root)
    (root / "corpus.jsonl").write_text("[1, 2]\n")
    with pytest.raises(DatasetFormatError, match="JSON object"):
        load(root)


def test_a_missing_file_and_an_unknown_split_fail(tmp_path: Path) -> None:
    root = write_beir(tmp_path)
    with pytest.raises(DatasetFormatError, match="train.tsv"):
        load(root, split="train")
    with pytest.raises(ValueError, match="no split"):
        load(root, split="validation")


def test_sha256_hashes_corpus_queries_and_qrels_bytes_in_that_order(tmp_path: Path) -> None:
    root = write_beir(tmp_path)
    expected = hashlib.sha256(
        (root / "corpus.jsonl").read_bytes()
        + (root / "queries.jsonl").read_bytes()
        + (root / "qrels" / "test.tsv").read_bytes()
    ).hexdigest()
    first = load(root).sha256
    assert first == expected
    (root / "qrels" / "test.tsv").write_text(HEADER + "q1\td1\t2\n")
    assert load(root).sha256 != first


def test_numeric_ids_are_read_as_strings(tmp_path: Path) -> None:
    root = write_beir(
        tmp_path,
        corpus=[{"_id": 7, "text": "x"}],
        queries=[{"_id": 9, "text": "y"}],
        qrels=HEADER + "9\t7\t1\n",
    )
    loaded = load(root)
    assert loaded.corpus[0].doc_id == "7"
    assert dict(loaded.queries[0].qrels) == {"7": 1}
