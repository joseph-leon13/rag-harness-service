"""LLM rendering tollgate (slice E3): a fake chat model through the model provider interface."""

import json
from pathlib import Path

import pytest
from langchain_core.messages import BaseMessage

from rag_harness_service.evals.synthetic.facts import Fact
from rag_harness_service.evals.synthetic.generator import GenConfig, generate, write_dataset
from rag_harness_service.evals.synthetic.llm_render import (
    LlmRenderer,
    render_digest,
    validate_render,
)
from tests.fakes import FakeModelProvider, ScriptedChatModel

ALIAS = "synth-chat"


def _fact(entity_id: str, attribute: str, value: str, unit: str = "") -> Fact:
    return Fact(
        f"d.{attribute}", "alpha", "sku", entity_id, "hex bolt", attribute, value, "number", unit,
        "alpha-d", "prose",
    )  # fmt: skip


MINE = [_fact("SKU-304", "unit_price", "42.50", "USD"), _fact("SKU-304", "lead_time", "17", "days")]
TWIN = [
    _fact("SKU-304L", "unit_price", "51.25", "USD"),
    _fact("SKU-304L", "lead_time", "29", "days"),
]
GOOD = "SKU-304 costs 42.50 USD and ships in 17 days."


def _request(messages: list[BaseMessage]) -> list[dict[str, str]]:
    return json.loads(str(messages[-1].content))["facts"]


def faithful(messages: list[BaseMessage]) -> str:
    facts = _request(messages)
    return f"Entry {facts[0]['entity_id']}: " + "; ".join(
        f"{f['attribute']} {f['value']} {f['unit']}" for f in facts
    )


def renderer(responder, **kwargs) -> tuple[LlmRenderer, ScriptedChatModel, FakeModelProvider]:
    model = ScriptedChatModel(responder=responder)
    provider = FakeModelProvider(chat={ALIAS: model})
    return LlmRenderer(provider, ALIAS, **kwargs), model, provider


def test_a_faithful_reply_is_accepted_and_goes_through_the_provider_at_the_set_temperature() -> (
    None
):
    llm, model, provider = renderer(faithful)
    outcome = llm.render(MINE, TWIN, "TEMPLATE")
    assert outcome.source == "llm" and "42.50" in outcome.text and "17" in outcome.text
    assert provider.requested == [(ALIAS, 0.3)]
    assert llm.stats.as_dict() == {
        "llm": 1, "cache": 0, "fallback": 0, "fallback_invalid": 0, "fallback_error": 0,
    }  # fmt: skip
    assert len(model.calls) == 1


def test_a_reply_that_drops_a_value_falls_back_to_the_template_and_is_counted() -> None:
    llm, _, _ = renderer(lambda messages: "SKU-304 costs 42.50 USD.")
    outcome = llm.render(MINE, TWIN, "TEMPLATE")
    assert outcome.source == "fallback" and outcome.text == "TEMPLATE"
    assert outcome.problems == ("missing value of d.lead_time",)
    assert llm.stats.fallback_invalid == 1 and llm.stats.llm == 0


def test_a_reply_that_drops_the_entity_id_falls_back() -> None:
    llm, _, _ = renderer(lambda messages: "It costs 42.50 USD and ships in 17 days.")
    assert llm.render(MINE, TWIN, "TEMPLATE").text == "TEMPLATE"


def test_a_reply_that_carries_a_twin_value_falls_back() -> None:
    llm, _, _ = renderer(lambda messages: GOOD + " The longer SKU-304L is 51.25 USD.")
    outcome = llm.render(MINE, TWIN, "TEMPLATE")
    assert outcome.source == "fallback" and outcome.problems == (
        "twin value of d.unit_price present",
    )


def test_a_failing_model_falls_back_and_is_counted_apart() -> None:
    model = ScriptedChatModel(fail_with=RuntimeError("boom"))
    llm = LlmRenderer(FakeModelProvider(chat={ALIAS: model}), ALIAS)
    outcome = llm.render(MINE, TWIN, "TEMPLATE")
    assert outcome.text == "TEMPLATE" and outcome.problems == ("model error RuntimeError",)
    assert llm.stats.fallback_error == 1 and llm.stats.fallback_invalid == 0


def test_validator_matches_whole_tokens_after_nfkc() -> None:
    assert validate_render(GOOD, MINE, TWIN) == ()
    assert (
        validate_render("ＳＫＵ－３０４ 42.50 USD, 17 days", MINE, TWIN) == ()
    )  # full-width forms
    assert validate_render("SKU-304 42.50 USD, 17.5 days", MINE, TWIN)  # 17 is not 17.5
    assert validate_render("SKU-304 142.50 USD, 17 days", MINE, TWIN)  # 42.50 is not 142.50
    assert validate_render("SKU-3041 42.50 17", MINE, TWIN)  # the id is a whole token
    assert validate_render("SKU-304 42.50 USD, 17 days. Twin: 29", MINE, TWIN) == (
        "twin value of d.lead_time present",
    )
    assert validate_render("SKU-304 42.50 and 17.", MINE, TWIN) == ()  # sentence-final dot


def test_accepted_text_is_cached_by_digest_and_revalidated(tmp_path: Path) -> None:
    llm, model, _ = renderer(faithful, cache_dir=tmp_path)
    first = llm.render(MINE, TWIN, "TEMPLATE")
    again = llm.render(MINE, TWIN, "TEMPLATE")
    assert (first.source, again.source) == ("llm", "cache") and first.text == again.text
    assert len(model.calls) == 1 and llm.stats.cache == 1
    digest = render_digest(MINE, ALIAS, llm.prompt_version, llm.temperature)
    (tmp_path / f"{digest}.txt").write_text("tampered, no values", encoding="utf-8")
    assert llm.render(MINE, TWIN, "TEMPLATE").source == "llm"  # a bad cache entry is not trusted


def test_the_digest_covers_facts_model_prompt_version_and_temperature() -> None:
    base = render_digest(MINE, "m", "v1", 0.3)
    assert base == render_digest(MINE, "m", "v1", 0.3)
    variants = {
        render_digest(MINE, "n", "v1", 0.3),
        render_digest(MINE, "m", "v2", 0.3),
        render_digest(MINE, "m", "v1", 0.4),
        render_digest(TWIN, "m", "v1", 0.3),
    }
    assert base not in variants and len(variants) == 4


def test_generation_with_an_llm_keeps_ids_and_counts_fallbacks(tmp_path: Path) -> None:
    config = GenConfig(seed=5, per_tag_per_split=3)
    state = {"n": 0}

    def sometimes_drops(messages: list[BaseMessage]) -> str:
        state["n"] += 1
        text = faithful(messages)
        return text.replace(_request(messages)[0]["value"], "") if state["n"] % 4 == 0 else text

    llm, _, _ = renderer(sometimes_drops)
    plain, with_llm = generate(config), generate(config, llm)
    assert [q.query for q in plain.questions] == [q.query for q in with_llm.questions]
    assert plain.lifecycle == with_llm.lifecycle and plain.facts == with_llm.facts
    stats = llm.stats
    assert stats.llm + stats.fallback == len(plain.documents) and stats.fallback_invalid > 0
    template_text = {d.doc_id: d.text for d in plain.documents}
    fell_back = sum(d.text == template_text[d.doc_id] for d in with_llm.documents)
    assert fell_back == stats.fallback_invalid
    manifest = write_dataset(with_llm, tmp_path)
    assert manifest["llm"] == stats.as_dict()


@pytest.mark.parametrize("content", [["not", "text"], 5])
def test_a_non_text_reply_is_a_counted_fallback(content: object) -> None:
    class Odd(ScriptedChatModel):
        def _respond(self, messages):  # noqa: ANN001, ANN202
            return content  # type: ignore[return-value]

    llm = LlmRenderer(FakeModelProvider(chat={ALIAS: Odd()}), ALIAS)
    assert llm.render(MINE, TWIN, "TEMPLATE").source == "fallback"
