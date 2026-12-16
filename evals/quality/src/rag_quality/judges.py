"""The ONE place a judge is built, for DeepEval and RAGAS alike.

Both libraries fall back to a hosted model (OpenAI) when a metric gets no judge, a plain model name,
or default embeddings. Every metric here receives its judge from `build_judge`, which refuses to
build without an explicit Gateway URL and key, and refuses an alias that looks like an OpenAI model
name (RAGAS treats those specially, and a mistyped alias must not look like a real hosted model).

Structured output: both judges ask the Gateway for JSON that matches the metric's schema
(`response_format` json_schema), so the model is constrained to valid output instead of the
libraries parsing free text.
"""

import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import instructor
from deepeval.models import DeepEvalBaseLLM
from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel
from ragas.llms import llm_factory

HOSTED_LOOKING_ALIAS = re.compile(r"^(gpt|o\d|chatgpt|text-|davinci|babbage|claude|gemini)", re.I)
REQUEST_TIMEOUT_SECONDS = 120.0


# A judge URL on one of these is a hosted model provider, never our Gateway.
HOSTED_PROVIDER_DOMAINS = (
    "openai.com",
    "openai.azure.com",
    "anthropic.com",
    "googleapis.com",
    "confident-ai.com",
    "mistral.ai",
    "cohere.com",
    "cohere.ai",
)


def _check_base_url(base_url: str) -> None:
    parts = urlsplit(base_url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("judge base_url must be an http(s) URL with a host")
    host = parts.hostname.lower()
    if any(host == domain or host.endswith("." + domain) for domain in HOSTED_PROVIDER_DOMAINS):
        raise ValueError("judge base_url must be the Gateway, not a hosted model provider")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("judge base_url must not carry credentials, a query or a fragment")
    if not parts.path.rstrip("/").endswith("/v1"):
        raise ValueError(
            "judge base_url must be the Gateway's OpenAI-compatible root, ending in /v1"
        )


def _response_format(schema: type[BaseModel]) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
    }


class GatewayJudge(DeepEvalBaseLLM):
    """A DeepEval judge that calls one Gateway chat alias, nothing else."""

    def __init__(self, *, base_url: str, api_key: str, alias: str) -> None:
        self._alias = alias
        self._client = OpenAI(
            base_url=base_url, api_key=api_key, max_retries=1, timeout=REQUEST_TIMEOUT_SECONDS
        )
        self._async_client = AsyncOpenAI(
            base_url=base_url, api_key=api_key, max_retries=1, timeout=REQUEST_TIMEOUT_SECONDS
        )
        super().__init__(model=alias)

    def load_model(self, *args: Any, **kwargs: Any) -> "GatewayJudge":
        return self

    def _request(self, prompt: str, schema: type[BaseModel] | None) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self._alias,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }
        if schema is not None:
            request["response_format"] = _response_format(schema)
        return request

    @staticmethod
    def _parse(content: str | None, schema: type[BaseModel] | None) -> Any:
        text = content or ""
        return schema.model_validate_json(text) if schema is not None else text

    def generate(self, prompt: str, schema: type[BaseModel] | None = None, **kwargs: Any) -> Any:
        response = self._client.chat.completions.create(**self._request(prompt, schema))
        return self._parse(response.choices[0].message.content, schema)

    async def a_generate(
        self, prompt: str, schema: type[BaseModel] | None = None, **kwargs: Any
    ) -> Any:
        response = await self._async_client.chat.completions.create(**self._request(prompt, schema))
        return self._parse(response.choices[0].message.content, schema)

    def get_model_name(self, *args: Any, **kwargs: Any) -> str:
        return f"gateway:{self._alias}"


@dataclass(frozen=True)
class Judge:
    alias: str
    deepeval: GatewayJudge
    ragas: Any  # RAGAS's instructor-based LLM


def build_judge(*, base_url: str, api_key: str, alias: str) -> Judge:
    """Both libraries' judges for one Gateway alias. Raises ValueError on a missing or malformed
    URL, a missing key, or an alias that looks like a hosted model name."""
    if not base_url:
        raise ValueError("a judge needs an explicit Gateway base_url")
    _check_base_url(base_url)
    if not api_key:
        raise ValueError("a judge needs the Gateway key")
    if not alias or HOSTED_LOOKING_ALIAS.match(alias):
        raise ValueError("the judge alias must be a Gateway alias, not a hosted model name")
    ragas_client = AsyncOpenAI(
        base_url=base_url, api_key=api_key, max_retries=1, timeout=REQUEST_TIMEOUT_SECONDS
    )
    return Judge(
        alias=alias,
        deepeval=GatewayJudge(base_url=base_url, api_key=api_key, alias=alias),
        ragas=llm_factory(
            alias,
            provider="openai",
            client=ragas_client,
            mode=instructor.Mode.JSON_SCHEMA,
            temperature=0,
        ),
    )
