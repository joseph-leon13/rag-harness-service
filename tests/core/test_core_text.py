"""core/text.py: StorableText, the strip helpers and the repository guard, without a database."""

from dataclasses import dataclass
from datetime import UTC, datetime

import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

from rag_harness_service.core.text import (
    GUARDED_MARKER,
    NUL,
    NulRejectingRepository,
    StorableText,
    UnstorableTextError,
    find_nul,
    reject_nul,
    strip_nul,
    strip_nul_deep,
)


def test_strip_nul_removes_every_nul_and_returns_clean_text_unchanged() -> None:
    assert strip_nul("a\x00b\x00\x00c") == "abc"
    clean = "no nul here   \x01"
    assert strip_nul(clean) is clean


def test_strip_nul_deep_cleans_message_content_blocks() -> None:
    blocks = [{"type": "text", "text": "a\x00b"}, "c\x00", ("d\x00",), {"k\x00": 1}]

    assert strip_nul_deep(blocks) == [{"type": "text", "text": "ab"}, "c", ("d",), {"k": 1}]
    assert strip_nul_deep(7) == 7


def test_storable_text_rejects_nul_with_a_validation_error_that_does_not_echo_the_value() -> None:
    adapter = TypeAdapter(StorableText)

    assert adapter.validate_python("fine   \x01") == "fine   \x01"
    with pytest.raises(ValidationError) as raised:
        adapter.validate_python("secret\x00value")

    assert "NUL" in str(raised.value)
    assert "secret" not in str(raised.value.errors(include_input=False))


def test_reject_nul_is_the_validator_every_storable_type_uses() -> None:
    with pytest.raises(ValueError, match="NUL"):
        reject_nul(NUL)
    assert reject_nul("ok") == "ok"


@dataclass(frozen=True, slots=True)
class Inner:
    label: str


@dataclass(frozen=True, slots=True)
class Outer:
    inner: Inner
    tags: tuple[str, ...]
    meta: dict[str, str]
    vector: tuple[float, ...]
    when: datetime


def outer(**changes) -> Outer:
    values = {
        "inner": Inner("x"),
        "tags": ("a", "b"),
        "meta": {"k": "v"},
        "vector": (1.0, 2.0),
        "when": datetime(2026, 1, 1, tzinfo=UTC),
    }
    return Outer(**{**values, **changes})


@pytest.mark.parametrize(
    ("changes", "where"),
    [
        ({"inner": Inner("a\x00")}, "value.inner.label"),
        ({"tags": ("a", "b\x00")}, "value.tags[1]"),
        ({"meta": {"k": "v\x00"}}, "value.meta['k']"),
        ({"meta": {"k\x00": "v"}}, "value.meta[key]"),
    ],
)
def test_find_nul_walks_dataclasses_sequences_and_mappings_and_names_the_path(
    changes: dict, where: str
) -> None:
    assert find_nul(outer(**changes)) == where


def test_find_nul_is_none_for_clean_values_numbers_none_bytes_and_callables() -> None:
    assert find_nul(outer()) is None
    assert find_nul(None) is None and find_nul(3) is None and find_nul(b"a\x00") is None
    assert find_nul(lambda: "a\x00") is None
    assert find_nul(tuple(float(i) for i in range(5000))) is None  # an embedding: not iterated


class Store(NulRejectingRepository):
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    async def write(self, tenant: str, item: Outer, *, note: str | None = None) -> str:
        self.calls.append((tenant, item, note))
        return "ok"

    async def _private(self, value: str) -> str:
        return value

    def sync_method(self, value: str) -> str:
        return value


async def test_guard_wraps_public_coroutines_and_rejects_before_the_body_runs() -> None:
    store = Store()

    assert await store.write("t", outer(), note="n") == "ok"
    with pytest.raises(UnstorableTextError, match=r"argument item\.inner\.label"):
        await store.write("t", outer(inner=Inner("a\x00")))
    with pytest.raises(UnstorableTextError, match="argument note"):
        await store.write("t", outer(), note="n\x00")
    with pytest.raises(UnstorableTextError, match="argument tenant"):
        await store.write("t\x00", outer())

    assert len(store.calls) == 1  # the rejected calls never reached the body


async def test_guard_leaves_private_and_synchronous_methods_alone_and_marks_the_rest() -> None:
    store = Store()

    assert await store._private("a\x00") == "a\x00"
    assert store.sync_method("a\x00") == "a\x00"
    assert getattr(Store.write, GUARDED_MARKER) is True
    assert not hasattr(Store._private, GUARDED_MARKER)


async def test_guard_applies_to_overrides_in_further_subclasses() -> None:
    class Child(Store):
        async def write(self, tenant: str, item: Outer, *, note: str | None = None) -> str:
            return "child " + await super().write(tenant, item, note=note)

    assert await Child().write("t", outer()) == "child ok"
    with pytest.raises(UnstorableTextError):
        await Child().write("t", outer(tags=("\x00",)))


class Probe(BaseModel):
    text: StorableText
    optional: StorableText | None = None
    many: list[StorableText] = []


def test_storable_text_works_nested_in_optionals_and_lists() -> None:
    assert Probe(text="a", optional=None, many=["b"]).many == ["b"]
    for bad in (
        {"text": "\x00"},
        {"text": "a", "optional": "\x00"},
        {"text": "a", "many": ["\x00"]},
    ):
        with pytest.raises(ValidationError):
            Probe(**bad)
