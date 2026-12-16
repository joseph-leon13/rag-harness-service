"""Deterministic text templates: documents (prose, markdown table, CSV, list) and questions."""

import random

from rag_harness_service.evals.synthetic.facts import (
    ATTRIBUTE_BY_KEY,
    Entity,
    Fact,
    RenderStyle,
)

MEDIA_TYPES: dict[RenderStyle, str] = {
    "prose": "text/plain",
    "table": "text/markdown",
    "csv": "text/csv",
    "list": "text/plain",
}


def _with_unit(fact: Fact) -> str:
    return f"{fact.value} {fact.unit}" if fact.unit else fact.value


def render_document(entity: Entity, facts: list[Fact], style: RenderStyle) -> tuple[str, str]:
    """(title, text) for one entity document. Every value and the entity id appear verbatim."""
    title = f"{entity.entity_id} {entity.kind} record"
    if style == "prose":
        sentences = [
            f"The {ATTRIBUTE_BY_KEY[f.attribute].label} of {entity.entity_id} "
            f"({entity.name}) is {_with_unit(f)}."
            for f in facts
        ]
        return title, f"Record for {entity.entity_id}. " + " ".join(sentences) + "\n"
    if style == "table":
        rows = [f"| {ATTRIBUTE_BY_KEY[f.attribute].label} | {f.value} | {f.unit} |" for f in facts]
        header = [
            f"# {entity.entity_id} ({entity.name})",
            "",
            "| attribute | value | unit |",
            "| --- | --- | --- |",
        ]
        return title, "\n".join([*header, *rows]) + "\n"
    if style == "csv":
        rows = [
            f"{entity.entity_id},{entity.name},{ATTRIBUTE_BY_KEY[f.attribute].label},"
            f"{f.value},{f.unit}"
            for f in facts
        ]
        return title, "\n".join(["entity_id,entity_name,attribute,value,unit", *rows]) + "\n"
    lines = [f"{entity.entity_id} ({entity.name}):"]
    lines += [f"- {ATTRIBUTE_BY_KEY[f.attribute].label}: {_with_unit(f)}" for f in facts]
    return title, "\n".join(lines) + "\n"


def lookup_question(entity_id: str, attribute: str) -> str:
    return f"What is the {ATTRIBUTE_BY_KEY[attribute].label} of {entity_id}?"


def table_question(entity_id: str, attribute: str) -> str:
    return f"In the record table for {entity_id}, what is the {ATTRIBUTE_BY_KEY[attribute].label}?"


def paraphrase_question(rng: random.Random, entity_name: str, attribute: str) -> str:
    """The entity by name and the attribute by a paraphrase: the id never appears."""
    return rng.choice(ATTRIBUTE_BY_KEY[attribute].paraphrases).format(name=entity_name)
