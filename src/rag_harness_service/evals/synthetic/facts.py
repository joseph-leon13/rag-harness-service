"""Facts and entities of the synthetic dataset. Everything here is a code or a measurement: there
are no person names anywhere (avoids PII-like artifacts), and entities are generated from a seeded
`random.Random` only, so the same seed gives the same entities and values.

Confusable pairs are built on purpose (`SKU-304`/`SKU-304L`, `E1042`/`E1043`): the twin carries the
SAME attributes with DIFFERENT values, and no value is shared inside a twin group, so a wrong
answer that used the twin's document is distinguishable from the right one."""

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final, Literal

ValueKind = Literal["number", "code", "date"]
RenderStyle = Literal["prose", "table", "csv", "list"]
RENDER_STYLES: Final[tuple[RenderStyle, ...]] = ("prose", "table", "csv", "list")
MAX_VALUE_TRIES: Final = 200


class GenerationError(ValueError):
    """The configuration cannot produce a dataset that meets its own guarantees."""


@dataclass(frozen=True, slots=True)
class Fact:
    fact_id: str
    tenant_key: str
    entity_kind: str
    entity_id: str
    entity_name: str
    attribute: str
    value: str
    value_kind: ValueKind
    unit: str  # "" when the value has none
    doc_id: str
    render: RenderStyle


@dataclass(frozen=True, slots=True)
class Entity:
    tenant_key: str
    kind: str
    entity_id: str
    name: str
    twin_id: str | None = None  # the confusable twin in the same tenant, when there is one


@dataclass(frozen=True, slots=True)
class AttributeSpec:
    key: str
    label: str
    value_kind: ValueKind
    unit: str
    paraphrases: tuple[str, ...]  # question templates; `{name}` is the entity name, never the id
    make_value: Callable[[random.Random], str]


def _number(low: int, high: int, decimals: int) -> Callable[[random.Random], str]:
    def make(rng: random.Random) -> str:
        scaled = rng.randint(low * 10**decimals, high * 10**decimals)
        return f"{scaled / 10**decimals:.{decimals}f}"

    return make


def _code(prefix_letters: str, groups: int) -> Callable[[random.Random], str]:
    def make(rng: random.Random) -> str:
        letter = rng.choice(prefix_letters)
        return letter + "".join(f"-{rng.randint(1, 99):02d}" for _ in range(groups))

    return make


def _date(rng: random.Random) -> str:
    return f"{rng.randint(2026, 2028)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"


ATTRIBUTES: Final[tuple[AttributeSpec, ...]] = (
    AttributeSpec(
        "unit_price",
        "unit price",
        "number",
        "USD",
        ("How much does the {name} cost?", "What do we pay for one {name}?"),
        _number(2, 900, 2),
    ),
    AttributeSpec(
        "lead_time",
        "lead time",
        "number",
        "days",
        ("How long until the {name} is delivered?", "How many days to receive the {name}?"),
        _number(3, 180, 0),
    ),
    AttributeSpec(
        "net_weight",
        "net weight",
        "number",
        "kg",
        ("How heavy is the {name}?", "What does the {name} weigh?"),
        _number(1, 400, 2),
    ),
    AttributeSpec(
        "warranty",
        "warranty period",
        "number",
        "months",
        ("How long is the warranty on the {name}?", "For how many months is the {name} covered?"),
        _number(6, 120, 0),
    ),
    AttributeSpec(
        "bin_location",
        "bin location",
        "code",
        "",
        ("Where is the {name} stored?", "Which bin holds the {name}?"),
        _code("ABCDEFGH", 2),
    ),
    AttributeSpec(
        "review_date",
        "review date",
        "date",
        "",
        ("When is the {name} next reviewed?", "On what date is the {name} due for review?"),
        _date,
    ),
)
ATTRIBUTE_BY_KEY: Final = {spec.key: spec for spec in ATTRIBUTES}

# kind -> (id prefix/format, twin rule, name nouns). Ids carry the tenant's numeric range so two
# tenants never share an entity id (the cross-tenant questions rely on that).
_ADJECTIVES: Final = (
    "hex",
    "flanged",
    "coated",
    "sealed",
    "threaded",
    "braided",
    "forged",
    "ribbed",
    "tapered",
    "slotted",
)
_NOUNS: Final[dict[str, tuple[str, ...]]] = {
    "sku": (
        "bolt",
        "bracket",
        "gasket",
        "washer",
        "coupling",
        "bearing",
        "spacer",
        "clamp",
        "fitting",
        "nozzle",
    ),
    "asset": (
        "pump",
        "compressor",
        "conveyor",
        "chiller",
        "furnace",
        "mixer",
        "press",
        "boiler",
        "lathe",
        "turbine",
    ),
    "vendor": (
        "supplier",
        "depot",
        "foundry",
        "wholesaler",
        "workshop",
        "mill",
        "carrier",
        "warehouse",
        "distributor",
        "forwarder",
    ),
}
KINDS: Final[tuple[str, ...]] = tuple(_NOUNS)
# Ids from the absent range are never generated: tenant ranges stay below 900 / 2000.
ABSENT_IDS: Final[dict[str, tuple[str, ...]]] = {
    "sku": ("SKU-901", "SKU-917", "SKU-932", "SKU-955", "SKU-978", "SKU-990"),
    "asset": ("E9001", "E9017", "E9032", "E9055", "E9078", "E9090"),
    "vendor": ("V-901", "V-917", "V-932", "V-955", "V-978", "V-990"),
}


def _id_range(kind: str, tenant_index: int) -> tuple[int, int]:
    if kind == "asset":
        return 1000 + 500 * tenant_index, 1499 + 500 * tenant_index
    return 100 + 350 * tenant_index, 449 + 350 * tenant_index


def _format_id(kind: str, number: int, *, twin: bool) -> str:
    if kind == "sku":
        return f"SKU-{number}" + ("L" if twin else "")
    if kind == "vendor":
        return f"V-{number}" + ("B" if twin else "")
    return f"E{number}"  # an asset twin is the next number, so `number` is already the twin's


def make_entities(
    rng: random.Random, tenant_key: str, tenant_index: int, count: int, twin_pairs: int
) -> list[Entity]:
    """`count` entities in total, `twin_pairs` of which are confusable pairs (2 entities each)."""
    if twin_pairs * 2 > count:
        raise GenerationError("more twin entities than entities")
    used_numbers: set[int] = set()
    used_names: set[str] = set()
    entities: list[Entity] = []

    def fresh_name(kind: str) -> str:
        for _ in range(MAX_VALUE_TRIES):
            name = f"{rng.choice(_ADJECTIVES)} {rng.choice(_NOUNS[kind])}"
            if name not in used_names:
                used_names.add(name)
                return name
        raise GenerationError("could not draw a unique entity name")

    def fresh_number(kind: str, *, need_next: bool) -> int:
        low, high = _id_range(kind, tenant_index)
        for _ in range(MAX_VALUE_TRIES):
            number = rng.randint(low, high - 1)
            taken = {number, number + 1} if need_next else {number}
            if not taken & used_numbers:
                used_numbers.update(taken)
                return number
        raise GenerationError("could not draw a unique entity number")

    for slot in range(count - twin_pairs * 2):
        kind = KINDS[slot % len(KINDS)]
        number = fresh_number(kind, need_next=False)
        entities.append(
            Entity(tenant_key, kind, _format_id(kind, number, twin=False), fresh_name(kind))
        )
    for pair in range(twin_pairs):
        kind = KINDS[pair % len(KINDS)]
        number = fresh_number(kind, need_next=True)
        base_id = _format_id(kind, number, twin=False)
        twin_number = number + 1 if kind == "asset" else number
        twin_id = _format_id(kind, twin_number, twin=kind != "asset")
        name = fresh_name(kind)
        entities.append(Entity(tenant_key, kind, base_id, name, twin_id))
        entities.append(Entity(tenant_key, kind, twin_id, f"{name} extended", base_id))
    return entities


def make_group_facts(
    rng: random.Random,
    group: Sequence[Entity],
    doc_ids: dict[str, str],
    styles: dict[str, RenderStyle],
    attributes_per_entity: int,
) -> list[Fact]:
    """Facts for one entity, or a twin pair: the twin gets the same attributes with values that
    differ from every value in the group, so a twin value is never mistaken for the entity one."""
    attributes = sorted(
        rng.sample(range(len(ATTRIBUTES)), attributes_per_entity),
    )
    seen: set[str] = set()
    facts: list[Fact] = []
    for entity in group:
        for index in attributes:
            spec = ATTRIBUTES[index]
            for _ in range(MAX_VALUE_TRIES):
                value = spec.make_value(rng)
                if value not in seen:
                    seen.add(value)
                    break
            else:
                raise GenerationError(f"could not draw a distinct {spec.key} value")
            doc_id = doc_ids[entity.entity_id]
            facts.append(
                Fact(
                    f"{doc_id}.{spec.key}",
                    entity.tenant_key,
                    entity.kind,
                    entity.entity_id,
                    entity.name,
                    spec.key,
                    value,
                    spec.value_kind,
                    spec.unit,
                    doc_id,
                    styles[entity.entity_id],
                )
            )
    return facts
