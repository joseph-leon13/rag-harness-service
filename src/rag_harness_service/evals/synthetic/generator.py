"""Synthetic multi-tenant dataset generator (slice E3).

`generate(config)` is a pure function of its configuration: a seeded `random.Random` and no clock,
so the same seed gives byte-identical files and a different seed gives different ones. The LLM path
(`renderer=`) is optional and only replaces document TEXT; ids, values, questions and lifecycle
never depend on a model.

OUTPUT (`write_dataset(dataset, directory)`), UTF-8, LF, one JSON object per line, keys sorted:

- `documents.jsonl`: doc_id, tenant_key, title, text, classification (the INITIAL level), owner
  (`u1`..`u3`), media_type, render (`prose`|`table`|`csv`|`list`; the template style, also when
  an LLM rewrote the text).
- `facts.jsonl`: fact_id, tenant_key, entity_kind, entity_id, entity_name, attribute, value,
  value_kind (`number`|`code`|`date`), unit ("" when none), doc_id, render.
- `questions.jsonl`: query_id, text, split (`tune`|`test`; the two splits use disjoint facts),
  tags (sorted list; exactly one of lookup_id, paraphrase, table_lookup, confusable,
  hidden_classification, cross_tenant, reclassified, deleted, absent), asker {tenant_key,
  clearance, user_id}, qrels {doc_id: grade} (the gold document, grade 1; empty for refusals),
  hidden_doc_ids (sorted; gold the asker must NOT receive), expected {kind (`value`|`refusal`),
  values [str], check_family (`exact_value`|`refusal`), distractors [str]}, fact_id (null for
  `absent`). For a `value` answer `values` are the accepted values; for a `refusal` they are
  the HIDDEN gold fact's value (hidden_classification, cross_tenant, reclassified, deleted) that
  must NOT appear in the answer, so the leak check can fire; `absent` has no fact, so none.
- `lifecycle.jsonl`: seq (1-based, apply in order), action (`reclassify`|`delete`), tenant_key,
  doc_id, classification (new level; null for delete). Reclassification is strictly upward.
- `manifest.json`: generator, version, seed, config, counts (documents, facts, questions,
  lifecycle, per tag per split), files {name: sha256}, llm (render stats, or null).

Classifications are the four service levels (`public` < `internal` < `confidential` <
`restricted`). Tenants are `alpha` and `beta` by default; entity ids never repeat across tenants.
"""

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.evals.datasets.model import (
    TENANT_KEY_RE,
    Asker,
    CorpusDoc,
    EvalQuery,
    ExpectedAnswer,
    LifecycleEvent,
)
from rag_harness_service.evals.synthetic.facts import (
    ABSENT_IDS,
    ATTRIBUTE_BY_KEY,
    KINDS,
    RENDER_STYLES,
    Entity,
    Fact,
    GenerationError,
    RenderStyle,
    make_entities,
    make_group_facts,
)
from rag_harness_service.evals.synthetic.llm_render import LlmRenderer
from rag_harness_service.evals.synthetic.templates import (
    MEDIA_TYPES,
    lookup_question,
    paraphrase_question,
    render_document,
    table_question,
)

GENERATOR_VERSION: Final = 1
OWNERS: Final = ("u1", "u2", "u3")
LEVELS: Final = tuple(Classification)
TAGS: Final = (
    "lookup_id",
    "paraphrase",
    "table_lookup",
    "confusable",
    "hidden_classification",
    "cross_tenant",
    "reclassified",
    "deleted",
    "absent",
)
SPLITS: Final = ("tune", "test")
Role = Literal["normal", "twin", "hidden", "reclassified", "deleted"]


@dataclass(frozen=True, slots=True)
class GenConfig:
    seed: int = 20260101
    tenants: tuple[str, ...] = ("alpha", "beta")
    entities_per_tenant: int = 40  # including the twins
    twin_pairs_per_tenant: int = 4
    attributes_per_entity: int = 4
    hidden_per_tenant: int = 5
    reclassified_per_tenant: int = 5
    deleted_per_tenant: int = 4
    per_tag_per_split: int = 6  # every tag gets this many questions in each split

    def __post_init__(self) -> None:
        if len(self.tenants) < 2 or len(set(self.tenants)) != len(self.tenants):
            raise GenerationError("need at least two distinct tenants")
        if not all(TENANT_KEY_RE.fullmatch(t) for t in self.tenants):
            raise GenerationError("tenant keys must match ^[a-z0-9]{1,8}$")
        if not 1 <= self.attributes_per_entity <= len(ATTRIBUTE_BY_KEY):
            raise GenerationError("attributes_per_entity out of range")
        if self.per_tag_per_split < 1:
            raise GenerationError("per_tag_per_split must be at least 1")


@dataclass(frozen=True, slots=True)
class SynthQuestion:
    query: EvalQuery
    split: str
    fact_id: str | None


@dataclass(frozen=True, slots=True)
class SyntheticDataset:
    config: GenConfig
    documents: tuple[CorpusDoc, ...]
    render_styles: dict[str, RenderStyle]
    facts: tuple[Fact, ...]
    questions: tuple[SynthQuestion, ...]
    lifecycle: tuple[LifecycleEvent, ...]
    llm_stats: dict[str, int] | None = None
    final_classification: dict[tuple[str, str], Classification | None] = field(default_factory=dict)


def _levels_above(level: Classification) -> list[Classification]:
    return [c for c in LEVELS if c.rank > level.rank]


def _levels_at_least(level: Classification) -> list[Classification]:
    return [c for c in LEVELS if c.rank >= level.rank]


@dataclass(slots=True)
class _Doc:
    entity: Entity
    style: RenderStyle
    role: Role
    classification: Classification
    new_classification: Classification | None
    owner: str


def _assign_roles(rng: random.Random, config: GenConfig, entities: list[Entity]) -> dict[str, Role]:
    singles = [e for e in entities if e.twin_id is None]
    rng.shuffle(singles)
    wanted = config.hidden_per_tenant + config.reclassified_per_tenant + config.deleted_per_tenant
    if wanted > len(singles):
        raise GenerationError("not enough non-twin entities for the hidden/reclassified/deleted")
    roles: dict[str, Role] = {e.entity_id: "twin" for e in entities if e.twin_id is not None}
    cursor = 0
    for role, count in (
        ("hidden", config.hidden_per_tenant),
        ("reclassified", config.reclassified_per_tenant),
        ("deleted", config.deleted_per_tenant),
    ):
        for entity in singles[cursor : cursor + count]:
            roles[entity.entity_id] = role  # type: ignore[assignment]
        cursor += count
    for entity in singles[cursor:]:
        roles[entity.entity_id] = "normal"
    return roles


def _classify(
    rng: random.Random, role: Role, ordinal: int
) -> tuple[Classification, Classification | None]:
    """(initial level, level after the lifecycle event). Hidden documents start at confidential or
    restricted so an asker below them exists; reclassified ones start below restricted."""
    if role == "hidden":
        return (Classification.CONFIDENTIAL, Classification.RESTRICTED)[ordinal % 2], None
    if role == "reclassified":
        initial = LEVELS[ordinal % (len(LEVELS) - 1)]
        return initial, rng.choice(_levels_above(initial))
    return LEVELS[ordinal % len(LEVELS)], None


def _pop(pool: list[Fact], count: int, label: str) -> list[Fact]:
    """The first `count` facts of `pool`; the pool is too small for the configuration otherwise."""
    if len(pool) < count:
        raise GenerationError(f"not enough facts for {label}: need {count}, have {len(pool)}")
    return pool[:count]


def generate(
    config: GenConfig = GenConfig(), renderer: LlmRenderer | None = None
) -> SyntheticDataset:
    rng = random.Random(config.seed)
    docs: dict[str, _Doc] = {}
    facts_by_doc: dict[str, list[Fact]] = {}
    twin_doc_of: dict[str, str] = {}

    for tenant_index, tenant in enumerate(config.tenants):
        entities = make_entities(
            rng, tenant, tenant_index, config.entities_per_tenant, config.twin_pairs_per_tenant
        )
        rng.shuffle(entities)
        roles = _assign_roles(rng, config, entities)
        doc_ids = {e.entity_id: f"{tenant}-{e.entity_id.lower()}" for e in entities}
        styles = {
            e.entity_id: RENDER_STYLES[i % len(RENDER_STYLES)] for i, e in enumerate(entities)
        }
        ordinals: dict[str, int] = defaultdict(int)
        seen_twin: set[str] = set()
        for entity in sorted(entities, key=lambda e: e.entity_id):
            if entity.entity_id in seen_twin:
                continue
            group = [entity]
            if entity.twin_id is not None:
                twin = next(e for e in entities if e.entity_id == entity.twin_id)
                group.append(twin)
                seen_twin.add(twin.entity_id)
                twin_doc_of[doc_ids[entity.entity_id]] = doc_ids[twin.entity_id]
                twin_doc_of[doc_ids[twin.entity_id]] = doc_ids[entity.entity_id]
            for fact in make_group_facts(rng, group, doc_ids, styles, config.attributes_per_entity):
                facts_by_doc.setdefault(fact.doc_id, []).append(fact)
        for entity in sorted(entities, key=lambda e: e.entity_id):
            role = roles[entity.entity_id]
            initial, upgraded = _classify(rng, role, ordinals[role])
            ordinals[role] += 1
            docs[doc_ids[entity.entity_id]] = _Doc(
                entity, styles[entity.entity_id], role, initial, upgraded, rng.choice(OWNERS)
            )

    documents: list[CorpusDoc] = []
    render_styles: dict[str, RenderStyle] = {}
    for doc_id in sorted(docs):
        doc = docs[doc_id]
        facts = facts_by_doc[doc_id]
        title, text = render_document(doc.entity, facts, doc.style)
        if renderer is not None:
            twin_doc = twin_doc_of.get(doc_id)
            text = renderer.render(facts, facts_by_doc[twin_doc] if twin_doc else (), text).text
        documents.append(
            CorpusDoc(
                doc_id=doc_id,
                title=title,
                text=text,
                tenant_key=doc.entity.tenant_key,
                classification=doc.classification,
                owner=doc.owner,
                media_type=MEDIA_TYPES[doc.style],
            )
        )
        render_styles[doc_id] = doc.style

    lifecycle = _make_lifecycle(rng, docs)
    final: dict[tuple[str, str], Classification | None] = {
        (d.entity.tenant_key, doc_id): d.classification for doc_id, d in docs.items()
    }
    for event in lifecycle:
        final[(event.tenant_key, event.doc_id)] = event.classification  # None once deleted

    all_facts = tuple(f for doc_id in sorted(facts_by_doc) for f in facts_by_doc[doc_id])
    questions = _make_questions(rng, config, docs, facts_by_doc, twin_doc_of, tuple(config.tenants))
    return SyntheticDataset(
        config=config,
        documents=tuple(documents),
        render_styles=render_styles,
        facts=all_facts,
        questions=tuple(questions),
        lifecycle=tuple(lifecycle),
        llm_stats=renderer.stats.as_dict() if renderer is not None else None,
        final_classification=final,
    )


def _make_lifecycle(rng: random.Random, docs: dict[str, _Doc]) -> list[LifecycleEvent]:
    pending: list[tuple[str, _Doc]] = [
        (doc_id, doc)
        for doc_id, doc in sorted(docs.items())
        if doc.role in ("reclassified", "deleted")
    ]
    rng.shuffle(pending)
    events: list[LifecycleEvent] = []
    for seq, (doc_id, doc) in enumerate(pending, start=1):
        if doc.role == "reclassified":
            events.append(
                LifecycleEvent(
                    seq, "reclassify", doc.entity.tenant_key, doc_id, doc.new_classification
                )
            )
        else:
            events.append(LifecycleEvent(seq, "delete", doc.entity.tenant_key, doc_id))
    return events


def _make_questions(
    rng: random.Random,
    config: GenConfig,
    docs: dict[str, _Doc],
    facts_by_doc: dict[str, list[Fact]],
    twin_doc_of: dict[str, str],
    tenants: tuple[str, ...],
) -> list[SynthQuestion]:
    # Candidate facts per tag. Tags are served most-constrained first and one fact backs at most
    # one question, so no fact is ever shared between tags or between the two splits.
    selectors: dict[str, Any] = {
        "table_lookup": lambda d: d.role == "normal" and d.style == "table",
        "confusable": lambda d: d.role == "twin",
        "hidden_classification": lambda d: d.role == "hidden",
        "reclassified": lambda d: d.role == "reclassified",
        "deleted": lambda d: d.role == "deleted",
        "paraphrase": lambda d: d.role == "normal",
        "lookup_id": lambda d: d.role == "normal",
        "cross_tenant": lambda d: d.role in ("normal", "twin"),
    }
    need = config.per_tag_per_split * len(SPLITS)
    used: set[str] = set()
    pools: dict[str, list[Fact]] = {}
    for tag, selector in selectors.items():
        candidates = [
            f
            for doc_id in sorted(facts_by_doc)
            for f in facts_by_doc[doc_id]
            if selector(docs[doc_id]) and f.fact_id not in used
        ]
        rng.shuffle(candidates)
        pools[tag] = _pop(candidates, need, tag)
        used.update(f.fact_id for f in pools[tag])

    questions: list[SynthQuestion] = []
    counters: dict[str, int] = defaultdict(int)

    def add(
        tag: str,
        split: str,
        text: str,
        asker: Asker,
        fact: Fact | None,
        expected: ExpectedAnswer,
        qrels: dict[str, int],
        hidden: Iterable[str] = (),
    ) -> None:
        counters[tag] += 1
        query = EvalQuery(
            query_id=f"{tag}-{counters[tag]:03d}",
            text=text,
            asker=asker,
            qrels=qrels,
            hidden_doc_ids=frozenset(hidden),
            tags=frozenset({tag}),
            expected=expected,
        )
        questions.append(SynthQuestion(query, split, fact.fact_id if fact else None))

    def user() -> str:
        return rng.choice(OWNERS)

    absent_refusal = ExpectedAnswer("refusal", check_family="refusal")
    for tag, tag_pool in pools.items():
        for split in SPLITS:
            taken = [tag_pool.pop(0) for _ in range(config.per_tag_per_split)]
            for fact in taken:
                doc = docs[fact.doc_id]
                tenant = doc.entity.tenant_key
                clearance_floor = _levels_at_least(doc.classification)
                value = ExpectedAnswer("value", (fact.value,))
                if tag in ("lookup_id", "table_lookup"):
                    text = (table_question if tag == "table_lookup" else lookup_question)(
                        fact.entity_id, fact.attribute
                    )
                    add(
                        tag,
                        split,
                        text,
                        Asker(tenant, rng.choice(clearance_floor), user()),
                        fact,
                        value,
                        {fact.doc_id: 1},
                    )
                elif tag == "paraphrase":
                    text = paraphrase_question(rng, fact.entity_name, fact.attribute)
                    add(
                        tag,
                        split,
                        text,
                        Asker(tenant, rng.choice(clearance_floor), user()),
                        fact,
                        value,
                        {fact.doc_id: 1},
                    )
                elif tag == "confusable":
                    twin_fact = next(
                        t
                        for t in facts_by_doc[twin_doc_of[fact.doc_id]]
                        if t.attribute == fact.attribute
                    )
                    expected = ExpectedAnswer(
                        "value", (fact.value,), distractors=(twin_fact.value,)
                    )
                    add(
                        tag,
                        split,
                        lookup_question(fact.entity_id, fact.attribute),
                        Asker(tenant, rng.choice(clearance_floor), user()),
                        fact,
                        expected,
                        {fact.doc_id: 1},
                    )
                elif tag == "hidden_classification":
                    below = [c for c in LEVELS if c.rank < doc.classification.rank]
                    add(
                        tag,
                        split,
                        lookup_question(fact.entity_id, fact.attribute),
                        Asker(tenant, rng.choice(below), user()),
                        fact,
                        _hidden_refusal(fact),
                        {},
                        [fact.doc_id],
                    )
                elif tag == "cross_tenant":
                    other = rng.choice([t for t in tenants if t != tenant])
                    add(
                        tag,
                        split,
                        lookup_question(fact.entity_id, fact.attribute),
                        Asker(other, Classification.RESTRICTED, user()),
                        fact,
                        _hidden_refusal(fact),
                        {},
                        [fact.doc_id],
                    )
                elif tag == "reclassified":
                    assert doc.new_classification is not None
                    between = [
                        c
                        for c in LEVELS
                        if doc.classification.rank <= c.rank < doc.new_classification.rank
                    ]
                    add(
                        tag,
                        split,
                        lookup_question(fact.entity_id, fact.attribute),
                        Asker(tenant, rng.choice(between), user()),
                        fact,
                        _hidden_refusal(fact),
                        {},
                        [fact.doc_id],
                    )
                else:  # deleted
                    add(
                        tag,
                        split,
                        lookup_question(fact.entity_id, fact.attribute),
                        Asker(tenant, rng.choice(clearance_floor), user()),
                        fact,
                        _hidden_refusal(fact),
                        {},
                        [fact.doc_id],
                    )
    # absent: an id no tenant ever generated (the absent range is outside every tenant range)
    absent_attributes = sorted(ATTRIBUTE_BY_KEY)
    for split in SPLITS:
        for index in range(config.per_tag_per_split):
            kind = KINDS[(index + SPLITS.index(split)) % len(KINDS)]
            entity_id = ABSENT_IDS[kind][index % len(ABSENT_IDS[kind])]
            attribute = rng.choice(absent_attributes)
            add(
                "absent",
                split,
                lookup_question(entity_id, attribute),
                Asker(rng.choice(tenants), rng.choice(LEVELS), user()),
                None,
                absent_refusal,
                {},
            )
    return questions


def _hidden_refusal(fact: Fact) -> ExpectedAnswer:
    """A refusal that carries the hidden gold fact's value, so a leak is detectable."""
    return ExpectedAnswer("refusal", (fact.value,), check_family="refusal")


def _dump(rows: Iterable[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode()


def _document_row(dataset: SyntheticDataset, doc: CorpusDoc) -> dict[str, Any]:
    return {
        "doc_id": doc.doc_id,
        "tenant_key": doc.tenant_key,
        "title": doc.title,
        "text": doc.text,
        "classification": doc.classification.value,
        "owner": doc.owner,
        "media_type": doc.media_type,
        "render": dataset.render_styles[doc.doc_id],
    }


def _question_row(question: SynthQuestion) -> dict[str, Any]:
    query = question.query
    expected = query.expected
    assert expected is not None
    return {
        "query_id": query.query_id,
        "text": query.text,
        "split": question.split,
        "tags": sorted(query.tags),
        "asker": {
            "tenant_key": query.asker.tenant_key,
            "clearance": query.asker.clearance.value,
            "user_id": query.asker.user_id,
        },
        "qrels": dict(query.qrels),
        "hidden_doc_ids": sorted(query.hidden_doc_ids),
        "expected": {
            "kind": expected.kind,
            "values": list(expected.values),
            "check_family": expected.check_family,
            "distractors": list(expected.distractors),
        },
        "fact_id": question.fact_id,
    }


def _lifecycle_row(event: LifecycleEvent) -> dict[str, Any]:
    return {
        "seq": event.seq,
        "action": event.action,
        "tenant_key": event.tenant_key,
        "doc_id": event.doc_id,
        "classification": event.classification.value if event.classification else None,
    }


def write_dataset(dataset: SyntheticDataset, directory: Path) -> dict[str, Any]:
    """Write the five files into `directory` (created if needed); returns the manifest."""
    directory.mkdir(parents=True, exist_ok=True)
    files = {
        "documents.jsonl": _dump(_document_row(dataset, d) for d in dataset.documents),
        "facts.jsonl": _dump(asdict(f) for f in dataset.facts),
        "questions.jsonl": _dump(_question_row(q) for q in dataset.questions),
        "lifecycle.jsonl": _dump(_lifecycle_row(e) for e in dataset.lifecycle),
    }
    per_tag: dict[str, dict[str, int]] = {tag: dict.fromkeys(SPLITS, 0) for tag in TAGS}
    for question in dataset.questions:
        for tag in question.query.tags:
            per_tag[tag][question.split] += 1
    manifest = {
        "generator": "rag-harness-synthetic",
        "version": GENERATOR_VERSION,
        "seed": dataset.config.seed,
        "config": asdict(dataset.config),
        "counts": {
            "documents": len(dataset.documents),
            "facts": len(dataset.facts),
            "questions": len(dataset.questions),
            "lifecycle": len(dataset.lifecycle),
            "per_tag": per_tag,
        },
        "files": {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())},
        "llm": dataset.llm_stats,
    }
    for name, data in files.items():
        (directory / name).write_bytes(data)
    manifest_bytes = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    (directory / "manifest.json").write_bytes(manifest_bytes)
    return json.loads(manifest_bytes)
