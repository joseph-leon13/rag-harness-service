"""Optional LLM rendering of a synthetic document (never the default: tests use the templates).

The model is reached only through `ModelProvider.chat(alias)` (the Gateway seam). Its output is
untrusted prose, so it crosses a TOLLGATE before it becomes a document: every fact value and the
entity id must appear verbatim after NFKC, and no value of the confusable twin may appear. Any
other text, or a model error, falls back to the deterministic template for that document, and the
fallback is counted (`RenderStats`, written to the manifest). Accepted texts are cached under
`digest(facts, model_id, prompt_version, temperature)`; a cached text is validated again."""

import hashlib
import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal

from langchain_core.messages import HumanMessage, SystemMessage

from rag_harness_service.evals.synthetic.facts import Fact
from rag_harness_service.gateway.types import ModelProvider

PROMPT_VERSION: Final = "v1"
DEFAULT_TEMPERATURE: Final = 0.3
SYSTEM_PROMPT: Final = (
    "You rewrite structured facts as a short, natural document. Copy every entity id and every "
    "value exactly as given, character for character. Do not add any other number, code or date. "
    "Do not mention any other entity. Reply with the document text only."
)

RenderSource = Literal["llm", "cache", "fallback"]


def nfkc(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def _contains_token(haystack: str, needle: str) -> bool:
    """`needle` as a whole token: not glued to a letter, digit, `.` or `-` on the left, nor to a
    letter or digit (or a decimal part) on the right: `17` is not in `17.5` or `E-17`."""
    pattern = rf"(?<![0-9A-Za-z.\-]){re.escape(needle)}(?![0-9A-Za-z]|\.[0-9])"
    return re.search(pattern, haystack) is not None


def validate_render(
    text: str, facts: Sequence[Fact], twin_facts: Sequence[Fact] = ()
) -> tuple[str, ...]:
    """The tollgate. Returns the problems found; an empty tuple means the text is accepted."""
    body = nfkc(text)
    problems: list[str] = []
    for entity_id in sorted({fact.entity_id for fact in facts}):
        if not _contains_token(body, nfkc(entity_id)):
            problems.append(f"missing entity id {entity_id}")
    for fact in facts:
        if not _contains_token(body, nfkc(fact.value)):
            problems.append(f"missing value of {fact.fact_id}")
    own_values = {nfkc(fact.value) for fact in facts}
    for twin in twin_facts:
        value = nfkc(twin.value)
        if value not in own_values and _contains_token(body, value):
            problems.append(f"twin value of {twin.fact_id} present")
    return tuple(problems)


@dataclass(slots=True)
class RenderStats:
    llm: int = 0
    cache: int = 0
    fallback_invalid: int = 0
    fallback_error: int = 0

    @property
    def fallback(self) -> int:
        return self.fallback_invalid + self.fallback_error

    def as_dict(self) -> dict[str, int]:
        return {
            "llm": self.llm,
            "cache": self.cache,
            "fallback": self.fallback,
            "fallback_invalid": self.fallback_invalid,
            "fallback_error": self.fallback_error,
        }


@dataclass(frozen=True, slots=True)
class RenderOutcome:
    text: str
    source: RenderSource
    problems: tuple[str, ...] = ()


def _fact_payload(fact: Fact) -> dict[str, str]:
    return {
        "fact_id": fact.fact_id,
        "entity_id": fact.entity_id,
        "entity_name": fact.entity_name,
        "attribute": fact.attribute,
        "value": fact.value,
        "unit": fact.unit,
        "render": fact.render,
    }


def render_digest(
    facts: Sequence[Fact], model_id: str, prompt_version: str, temperature: float
) -> str:
    payload = {
        "facts": [_fact_payload(fact) for fact in facts],
        "model_id": model_id,
        "prompt_version": prompt_version,
        "temperature": temperature,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


@dataclass(slots=True)
class LlmRenderer:
    provider: ModelProvider
    alias: str
    model_id: str = ""  # names the model in the cache key; the alias when empty
    temperature: float = DEFAULT_TEMPERATURE
    prompt_version: str = PROMPT_VERSION
    cache_dir: Path | None = None
    stats: RenderStats = field(default_factory=RenderStats)

    def render(
        self, facts: Sequence[Fact], twin_facts: Sequence[Fact], fallback_text: str
    ) -> RenderOutcome:
        """The document text for `facts`: the model's, if it passes the tollgate, else the
        template `fallback_text`."""
        digest = render_digest(
            facts, self.model_id or self.alias, self.prompt_version, self.temperature
        )
        cached = self._read_cache(digest)
        if cached is not None and not validate_render(cached, facts, twin_facts):
            self.stats.cache += 1
            return RenderOutcome(cached, "cache")
        try:
            text = self._ask(facts)
        except Exception as error:  # noqa: BLE001 - a model failure degrades one document only
            self.stats.fallback_error += 1
            return RenderOutcome(
                fallback_text, "fallback", (f"model error {type(error).__name__}",)
            )
        problems = validate_render(text, facts, twin_facts)
        if problems:
            self.stats.fallback_invalid += 1
            return RenderOutcome(fallback_text, "fallback", problems)
        self._write_cache(digest, text)
        self.stats.llm += 1
        return RenderOutcome(text, "llm")

    def _ask(self, facts: Sequence[Fact]) -> str:
        model = self.provider.chat(self.alias, temperature=self.temperature)
        request = {"facts": [_fact_payload(fact) for fact in facts]}
        reply = model.invoke(
            [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=json.dumps(request, sort_keys=True, ensure_ascii=False)),
            ]
        )
        content = reply.content
        if not isinstance(content, str):
            raise TypeError("the model returned a non-text reply")
        return content

    def _read_cache(self, digest: str) -> str | None:
        if self.cache_dir is None:
            return None
        path = self.cache_dir / f"{digest}.txt"
        return path.read_text(encoding="utf-8") if path.is_file() else None

    def _write_cache(self, digest: str, text: str) -> None:
        if self.cache_dir is None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.cache_dir / f"{digest}.txt").write_text(text, encoding="utf-8")
