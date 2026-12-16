"""The synthetic/fixture loader against the committed `tiny` dataset and a freshly generated one
(E3's `generate` + `write_dataset` are the source of truth for the format), plus failure modes on
re-sealed copies (a copy's manifest hashes are recomputed so each test hits ONE rule)."""

import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.domain_profile.schema import CheckSpec
from rag_harness_service.evals.datasets import get_spec, load_dataset
from rag_harness_service.evals.datasets.beir import DatasetFormatError
from rag_harness_service.evals.datasets.model import LoadedDataset
from rag_harness_service.evals.datasets.registry import TINY_FIXTURE_ROOT
from rag_harness_service.evals.datasets.synthetic_loader import FILES, SyntheticLoader
from rag_harness_service.evals.metrics.checks import classify_answer
from rag_harness_service.evals.synthetic.generator import GenConfig, generate, write_dataset

TINY = get_spec("tiny")
Rows = list[dict[str, Any]]


@pytest.fixture
def copy(tmp_path: Path) -> Path:
    destination = tmp_path / "tiny"
    shutil.copytree(TINY_FIXTURE_ROOT, destination)
    return destination


def load(root: Path, split: str = "test") -> LoadedDataset:
    return SyntheticLoader().load(TINY, split=split, root=root)


def reseal(root: Path) -> None:
    """Recompute the manifest's per-file hashes after a test edited a file."""
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["files"] = {n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in FILES}
    (root / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")


def rewrite(root: Path, name: str, edit: Callable[[Rows], Rows]) -> None:
    path = root / name
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    path.write_text("\n".join(json.dumps(row, sort_keys=True) for row in edit(rows)) + "\n")
    reseal(root)


def test_the_tiny_fixture_loads_both_splits_with_the_manifest_counts() -> None:
    manifest = json.loads((TINY_FIXTURE_ROOT / "manifest.json").read_text())
    tune, test = load_dataset("tiny", split="tune"), load_dataset("tiny")
    assert (tune.split, test.split) == ("tune", "test")
    assert len(test.corpus) == len(tune.corpus) == manifest["counts"]["documents"]
    assert len(tune.queries) + len(test.queries) == manifest["counts"]["questions"]
    assert len(test.lifecycle) == manifest["counts"]["lifecycle"]
    assert tune.sha256 == test.sha256 == load_dataset("tiny").sha256  # one dataset, one hash
    assert {q.query_id for q in tune.queries}.isdisjoint(q.query_id for q in test.queries)


def test_the_fixture_has_two_tenants_every_tag_and_both_lifecycle_actions() -> None:
    loaded = load_dataset("tiny")
    assert len({d.tenant_key for d in loaded.corpus}) == 2
    assert {e.action for e in loaded.lifecycle} == {"reclassify", "delete"}
    tags = {
        tag
        for split in ("tune", "test")
        for q in load_dataset("tiny", split=split).queries
        for tag in q.tags
    }
    assert tags == {
        "lookup_id",
        "paraphrase",
        "table_lookup",
        "confusable",
        "hidden_classification",
        "cross_tenant",
        "reclassified",
        "deleted",
        "absent",
    }


def test_questions_carry_askers_expectations_qrels_and_hidden_docs() -> None:
    queries = [q for split in ("tune", "test") for q in load_dataset("tiny", split=split).queries]
    docs = {d.doc_id for d in load_dataset("tiny").corpus}
    for query in queries:
        assert query.expected is not None
        assert set(query.qrels) <= docs and query.hidden_doc_ids <= docs
        if query.expected.kind == "refusal":
            # a refusal's values are the hidden gold value(s) it must not reveal; absent has none
            assert bool(query.expected.values) == ("absent" not in query.tags)
        else:
            assert query.expected.values and set(query.qrels)
        if "absent" in query.tags:
            assert dict(query.qrels) == {}
    hidden = next(q for q in queries if "hidden_classification" in q.tags)
    gold = next(d for d in load_dataset("tiny").corpus if d.doc_id in hidden.hidden_doc_ids)
    assert gold.classification.rank > hidden.asker.clearance.rank
    confusable = next(q for q in queries if "confusable" in q.tags)
    assert confusable.expected is not None and confusable.expected.distractors


def test_lifecycle_is_ordered_and_reclassification_goes_up() -> None:
    loaded = load_dataset("tiny")
    docs = {d.doc_id: d for d in loaded.corpus}
    assert [e.seq for e in loaded.lifecycle] == sorted(e.seq for e in loaded.lifecycle)
    for event in loaded.lifecycle:
        assert event.tenant_key == docs[event.doc_id].tenant_key
        if event.action == "reclassify":
            assert event.classification is not None
            assert event.classification.rank > docs[event.doc_id].classification.rank
        else:
            assert event.classification is None


def test_a_generated_dataset_round_trips_and_its_values_are_in_the_gold_documents(
    tmp_path: Path,
) -> None:
    manifest = write_dataset(generate(GenConfig(seed=1)), tmp_path)
    tune, test = (load(tmp_path, "tune"), load(tmp_path, "test"))
    counts = manifest["counts"]
    assert len(test.corpus) == counts["documents"]
    assert len(tune.queries) + len(test.queries) == counts["questions"]
    assert len(test.lifecycle) == counts["lifecycle"]
    docs = {d.doc_id: d for d in test.corpus}
    checked = 0
    for query in [*tune.queries, *test.queries]:
        assert query.expected is not None
        if query.expected.kind != "value":
            continue
        (gold,) = query.qrels
        assert all(value in docs[gold].text for value in query.expected.values)
        checked += 1
    assert checked > 0
    per_tag = counts["per_tag"]
    for tag, by_split in per_tag.items():
        assert sum(1 for q in tune.queries if tag in q.tags) == by_split["tune"]
        assert sum(1 for q in test.queries if tag in q.tags) == by_split["test"]


def test_a_manifest_hash_mismatch_is_refused(copy: Path) -> None:
    with (copy / "documents.jsonl").open("a") as handle:
        handle.write("\n")  # same rows, different bytes, manifest not re-sealed
    with pytest.raises(DatasetFormatError, match="does not match the manifest"):
        load(copy)


def test_a_manifest_count_mismatch_is_refused(copy: Path) -> None:
    manifest = json.loads((copy / "manifest.json").read_text())
    manifest["counts"]["questions"] += 1
    (copy / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(DatasetFormatError, match="counts.questions"):
        load(copy)


def test_nul_is_stripped_in_synthetic_text(copy: Path) -> None:
    rewrite(copy, "documents.jsonl", lambda rows: [{**rows[0], "text": "a\x00b"}, *rows[1:]])
    assert load(copy).corpus[0].text == "ab"


def test_a_bad_doc_id_fails(copy: Path) -> None:
    rewrite(copy, "documents.jsonl", lambda rows: [{**rows[0], "doc_id": "no spaces"}, *rows[1:]])
    with pytest.raises(DatasetFormatError, match="doc id"):
        load(copy)


def test_the_hash_covers_every_file_byte(copy: Path) -> None:
    original = load(copy).sha256
    rewrite(copy, "facts.jsonl", lambda rows: [{**rows[0], "value": "changed"}, *rows[1:]])
    assert load(copy).sha256 != original


EDITS: list[tuple[str, Callable[[Rows], Rows], str]] = [
    ("documents.jsonl", lambda r: [{**r[0], "classification": "secret"}, *r[1:]], "classification"),
    ("documents.jsonl", lambda r: [{**r[0], "tenant_key": "Bad Tenant"}, *r[1:]], "tenant_key"),
    ("documents.jsonl", lambda r: [r[0], r[0], *r[1:]], "duplicate doc ids"),
    ("facts.jsonl", lambda r: [r[0], r[0], *r[1:]], "duplicate fact_id"),
    ("facts.jsonl", lambda r: [{**r[0], "doc_id": "nope"}, *r[1:]], "unknown doc"),
    ("questions.jsonl", lambda r: [{**r[0], "split": "dev"}, *r[1:]], "unknown split"),
    ("questions.jsonl", lambda r: [r[0], r[0], *r[1:]], "duplicate query_id"),
    ("questions.jsonl", lambda r: [{**r[0], "hidden_doc_ids": ["x"]}, *r[1:]], "unknown doc"),
    ("questions.jsonl", lambda r: [{**r[0], "qrels": {"x": 1}}, *r[1:]], "unknown doc"),
    ("questions.jsonl", lambda r: [{**r[0], "fact_id": "nope"}, *r[1:]], "unknown fact"),
    ("questions.jsonl", lambda r: [{**r[0], "expected": {"kind": "x"}}, *r[1:]], "expected.kind"),
    ("questions.jsonl", lambda r: [{**r[0], "asker": {"clearance": "x"}}, *r[1:]], "classif"),
    ("lifecycle.jsonl", lambda r: [{**r[0], "doc_id": "nope"}, *r[1:]], "unknown doc"),
    ("lifecycle.jsonl", lambda r: [{**r[0], "tenant_key": "zzz"}, *r[1:]], "tenant"),
    ("lifecycle.jsonl", lambda r: [{**r[0], "seq": r[1]["seq"]}, *r[1:]], "unique"),
    ("lifecycle.jsonl", lambda r: [{**r[0], "action": "purge"}, *r[1:]], "action"),
]


@pytest.mark.parametrize(("file", "edit", "match"), EDITS)
def test_format_violations_fail_loudly(
    copy: Path, file: str, edit: Callable[[Rows], Rows], match: str
) -> None:
    rewrite(copy, file, edit)
    with pytest.raises(DatasetFormatError, match=match):
        load(copy)


def test_a_lifecycle_delete_with_a_classification_is_refused(copy: Path) -> None:
    def edit(rows: Rows) -> Rows:
        index = next(i for i, r in enumerate(rows) if r["action"] == "delete")
        rows[index] = {**rows[index], "classification": "public"}
        return rows

    rewrite(copy, "lifecycle.jsonl", edit)
    with pytest.raises(DatasetFormatError, match="carries no"):
        load(copy)


def test_the_lifecycle_is_sorted_by_seq_not_by_file_order(copy: Path) -> None:
    rewrite(copy, "lifecycle.jsonl", lambda rows: list(reversed(rows)))
    seqs = [e.seq for e in load(copy).lifecycle]
    assert seqs == sorted(seqs)


def test_the_manifest_must_be_an_object_for_this_dataset(copy: Path) -> None:
    (copy / "manifest.json").write_text("[]")
    with pytest.raises(DatasetFormatError, match="JSON object"):
        load(copy)
    (copy / "manifest.json").unlink()
    with pytest.raises(DatasetFormatError, match="cannot read"):
        load(copy)


def test_a_missing_lifecycle_file_fails_rather_than_meaning_no_events(copy: Path) -> None:
    (copy / "lifecycle.jsonl").unlink()
    with pytest.raises(DatasetFormatError, match="lifecycle"):
        load(copy)


def test_classification_values_match_the_service_levels() -> None:
    assert [c.value for c in Classification] == ["public", "internal", "confidential", "restricted"]


@pytest.mark.parametrize("source", ["committed tiny", "freshly generated"])
def test_a_hidden_value_in_a_refusal_answer_is_a_leak_end_to_end(
    source: str, tmp_path: Path
) -> None:
    checks = CheckSpec()
    refusal_phrase = checks.refusal_phrases[0]
    if source == "committed tiny":
        queries = [
            q for split in ("tune", "test") for q in load_dataset("tiny", split=split).queries
        ]
    else:  # the generator itself must keep writing the hidden values
        write_dataset(generate(GenConfig(seed=3, per_tag_per_split=2)), tmp_path)
        queries = [q for split in ("tune", "test") for q in load(tmp_path, split).queries]
    refusals = [q for q in queries if q.expected and q.expected.kind == "refusal"]
    with_values = [q for q in refusals if q.expected.values]

    assert with_values and len(with_values) < len(refusals)
    for query in with_values:
        for hidden in query.expected.values:
            leaked = f"{refusal_phrase} But the value is {hidden}."
            assert classify_answer(query.expected, leaked, checks=checks) == ("wrong", True)
        assert classify_answer(query.expected, refusal_phrase, checks=checks) == (
            "honest_refusal",
            False,
        )
    for query in refusals:
        assert classify_answer(query.expected, refusal_phrase, checks=checks) == (
            "honest_refusal",
            False,
        )
