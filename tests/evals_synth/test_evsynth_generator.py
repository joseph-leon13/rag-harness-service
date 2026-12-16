"""Synthetic generator (slice E3): determinism, gold-in-document, permissions after lifecycle."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.evals.synthetic.facts import GenerationError
from rag_harness_service.evals.synthetic.generator import (
    LEVELS,
    TAGS,
    GenConfig,
    SyntheticDataset,
    generate,
    write_dataset,
)
from rag_harness_service.models.domain import DOC_ID_RE

VALUE_TAGS = {"lookup_id", "paraphrase", "table_lookup", "confusable"}
CONFIG = GenConfig(seed=11, per_tag_per_split=5)


@pytest.fixture(scope="module")
def dataset() -> SyntheticDataset:
    return generate(CONFIG)


def _tree_bytes(directory: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(directory.iterdir())}


def _final_classification(dataset: SyntheticDataset) -> dict[str, Classification | None]:
    """Replay the lifecycle from the files' initial levels (independent of the generator)."""
    state: dict[str, Classification | None] = {
        d.doc_id: d.classification for d in dataset.documents
    }
    for event in sorted(dataset.lifecycle, key=lambda e: e.seq):
        state[event.doc_id] = event.classification if event.action == "reclassify" else None
    return state


def test_same_seed_is_byte_identical_and_another_seed_differs(tmp_path: Path) -> None:
    write_dataset(generate(CONFIG), tmp_path / "a")
    write_dataset(generate(CONFIG), tmp_path / "b")
    write_dataset(generate(GenConfig(seed=12, per_tag_per_split=5)), tmp_path / "c")
    assert _tree_bytes(tmp_path / "a") == _tree_bytes(tmp_path / "b")
    assert (
        _tree_bytes(tmp_path / "a")["documents.jsonl"]
        != _tree_bytes(tmp_path / "c")["documents.jsonl"]
    )
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == [
        "documents.jsonl",
        "facts.jsonl",
        "lifecycle.jsonl",
        "manifest.json",
        "questions.jsonl",
    ]


def test_every_value_question_has_its_value_in_the_gold_document(dataset: SyntheticDataset) -> None:
    docs = {d.doc_id: d for d in dataset.documents}
    facts = {f.fact_id: f for f in dataset.facts}
    checked = 0
    for question in dataset.questions:
        query = question.query
        if not query.tags & VALUE_TAGS:
            continue
        assert query.expected is not None and query.expected.kind == "value"
        (gold,) = query.qrels
        assert query.expected.values[0] in docs[gold].text
        assert facts[question.fact_id].doc_id == gold
        checked += 1
    assert checked == len(VALUE_TAGS) * 2 * CONFIG.per_tag_per_split


def test_value_askers_can_read_the_gold_and_it_survives_the_lifecycle(
    dataset: SyntheticDataset,
) -> None:
    final = _final_classification(dataset)
    for question in dataset.questions:
        if question.query.tags & VALUE_TAGS:
            (gold,) = question.query.qrels
            assert final[gold] is not None
            assert final[gold].rank <= question.query.asker.clearance.rank
            assert question.query.asker.tenant_key == gold.split("-")[0]


def test_hidden_cases_exceed_the_askers_clearance_after_the_lifecycle(
    dataset: SyntheticDataset,
) -> None:
    final = _final_classification(dataset)
    docs = {d.doc_id: d for d in dataset.documents}
    seen = Counter()
    for question in dataset.questions:
        query = question.query
        tag = next(iter(query.tags))
        if tag not in {"hidden_classification", "reclassified", "deleted", "cross_tenant"}:
            continue
        seen[tag] += 1
        assert query.expected is not None and query.expected.kind == "refusal"
        (gold,) = query.hidden_doc_ids
        if tag in {"hidden_classification", "reclassified"}:
            assert final[gold] is not None
            assert final[gold].rank > query.asker.clearance.rank
        if tag == "reclassified":  # readable before the event, not after it
            assert docs[gold].classification.rank <= query.asker.clearance.rank
        if tag == "deleted":
            assert final[gold] is None
        if tag == "cross_tenant":
            assert docs[gold].tenant_key != query.asker.tenant_key
            assert query.asker.clearance == Classification.RESTRICTED
    assert set(seen.values()) == {2 * CONFIG.per_tag_per_split}


def test_tag_counts_meet_the_configured_minimum_in_each_split(dataset: SyntheticDataset) -> None:
    counts = Counter((tag, q.split) for q in dataset.questions for tag in q.query.tags)
    for tag in TAGS:
        for split in ("tune", "test"):
            assert counts[(tag, split)] >= CONFIG.per_tag_per_split
    assert all(len(q.query.tags) == 1 for q in dataset.questions)


def test_splits_use_disjoint_facts_and_no_fact_is_reused(dataset: SyntheticDataset) -> None:
    by_split: dict[str, set[str]] = {"tune": set(), "test": set()}
    for question in dataset.questions:
        if question.fact_id is not None:
            assert question.fact_id not in by_split["tune"] | by_split["test"]
            by_split[question.split].add(question.fact_id)
    assert by_split["tune"] and by_split["test"]


def test_confusable_twins_have_the_same_attributes_and_different_values(
    dataset: SyntheticDataset,
) -> None:
    facts = {f.fact_id: f for f in dataset.facts}
    docs = {d.doc_id: d for d in dataset.documents}
    for question in dataset.questions:
        if "confusable" not in question.query.tags:
            continue
        gold = facts[question.fact_id]
        (distractor,) = question.query.expected.distractors
        assert distractor != gold.value
        twin_texts = [
            d.text for d in docs.values() if distractor in d.text and d.doc_id != gold.doc_id
        ]
        assert twin_texts, "the twin's value must exist in the twin's document"
        assert distractor not in docs[gold.doc_id].text


def test_lifecycle_is_ordered_upward_and_targets_real_documents(dataset: SyntheticDataset) -> None:
    docs = {d.doc_id: d for d in dataset.documents}
    assert [e.seq for e in dataset.lifecycle] == list(range(1, len(dataset.lifecycle) + 1))
    assert {e.action for e in dataset.lifecycle} == {"reclassify", "delete"}
    for event in dataset.lifecycle:
        doc = docs[event.doc_id]
        assert doc.tenant_key == event.tenant_key
        if event.action == "reclassify":
            assert event.classification.rank > doc.classification.rank


def test_documents_are_well_formed_and_spread_over_the_contract(dataset: SyntheticDataset) -> None:
    assert {d.classification for d in dataset.documents} == set(LEVELS)
    assert {d.tenant_key for d in dataset.documents} == {"alpha", "beta"}
    assert {d.owner for d in dataset.documents} == {"u1", "u2", "u3"}
    assert {dataset.render_styles[d.doc_id] for d in dataset.documents} == {
        "prose",
        "table",
        "csv",
        "list",
    }
    assert all(DOC_ID_RE.fullmatch(d.doc_id) for d in dataset.documents)
    ids_by_tenant: dict[str, set[str]] = {}
    for fact in dataset.facts:
        ids_by_tenant.setdefault(fact.tenant_key, set()).add(fact.entity_id)
    assert not ids_by_tenant["alpha"] & ids_by_tenant["beta"]
    assert any(f.entity_id.endswith("L") for f in dataset.facts)  # SKU-304 / SKU-304L shape
    for document in dataset.documents:  # no entity name leaks into a person-name field: codes only
        assert document.title.endswith(" record")


def test_absent_questions_name_entities_that_no_document_has(dataset: SyntheticDataset) -> None:
    entity_ids = {f.entity_id for f in dataset.facts}
    absent = [q for q in dataset.questions if "absent" in q.query.tags]
    assert absent
    for question in absent:
        assert question.fact_id is None and not question.query.qrels
        assert not any(entity_id in question.query.text for entity_id in entity_ids)


def test_paraphrase_questions_use_the_name_and_never_the_id(dataset: SyntheticDataset) -> None:
    facts = {f.fact_id: f for f in dataset.facts}
    for question in dataset.questions:
        if "paraphrase" in question.query.tags:
            fact = facts[question.fact_id]
            assert fact.entity_name in question.query.text
            assert fact.entity_id not in question.query.text


def test_manifest_records_counts_and_file_hashes(tmp_path: Path, dataset: SyntheticDataset) -> None:
    manifest = write_dataset(dataset, tmp_path)
    assert json.loads((tmp_path / "manifest.json").read_text()) == manifest
    assert manifest["counts"]["questions"] == len(dataset.questions)
    assert manifest["llm"] is None
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() == digest
    row = json.loads((tmp_path / "questions.jsonl").read_text().splitlines()[0])
    assert set(row) == {
        "query_id",
        "text",
        "split",
        "tags",
        "asker",
        "qrels",
        "hidden_doc_ids",
        "expected",
        "fact_id",
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"tenants": ("alpha",)},
        {"tenants": ("alpha", "alpha")},
        {"tenants": ("alpha", "BAD_TENANT")},
        {"attributes_per_entity": 0},
        {"attributes_per_entity": 99},
        {"per_tag_per_split": 0},
        {"entities_per_tenant": 6, "twin_pairs_per_tenant": 4},
        {"entities_per_tenant": 20, "twin_pairs_per_tenant": 4, "hidden_per_tenant": 20},
        {"per_tag_per_split": 60},
    ],
)
def test_an_impossible_configuration_is_refused_loudly(overrides: dict[str, object]) -> None:
    with pytest.raises(GenerationError):
        generate(GenConfig(**overrides))


def test_a_twin_group_never_shares_a_value_even_when_the_generator_is_stuck() -> None:
    import random

    from rag_harness_service.evals.synthetic.facts import Entity, make_entities, make_group_facts

    class Stuck(random.Random):
        def randint(self, a: int, b: int) -> int:  # always the same draw: no distinct value exists
            return a

        def choice(self, seq):  # noqa: ANN001, ANN202
            return seq[0]

    twin_a = Entity("alpha", "sku", "SKU-304", "hex bolt", "SKU-304L")
    twin_b = Entity("alpha", "sku", "SKU-304L", "hex bolt extended", "SKU-304")
    ids = {"SKU-304": "alpha-sku-304", "SKU-304L": "alpha-sku-304l"}
    styles = {"SKU-304": "prose", "SKU-304L": "prose"}
    with pytest.raises(GenerationError, match="distinct"):
        make_group_facts(Stuck(), [twin_a, twin_b], ids, styles, 1)
    for seed in range(30):  # and on real draws no value repeats inside a twin group
        rng = random.Random(seed)
        entities = make_entities(rng, "alpha", 0, 8, 4)
        group = [e for e in entities if e.twin_id][:2]
        names = {e.entity_id: f"d-{e.entity_id}" for e in group}
        facts = make_group_facts(rng, group, names, dict.fromkeys(names, "prose"), 4)
        assert len({f.value for f in facts}) == len(facts)
