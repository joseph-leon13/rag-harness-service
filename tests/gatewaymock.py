"""A scriptable mock of the LiteLLM Gateway for the real GatewayModelProvider (no network).

The SDK clients are backed by httpx2 and `verify` by httpx, so one `MockGateway` offers a transport
for each (`transport`, `verify_transport`); both answer from the same state and record every
request in `seen`. Defaults behave like a healthy Gateway: readiness with a body version, a model
list, chat completions that cite the retrieved document ids, and deterministic hashing embeddings.
Any path can be scripted with `script(suffix, *outcomes)`: each outcome is consumed once, in order,
and the last one repeats.
"""

import json
from dataclasses import dataclass, field
from typing import Any

import httpx
import httpx2
import pytest
from openai._base_client import BaseClient

from rag_harness_service.core.config import Settings
from rag_harness_service.gateway.client import GatewayModelProvider
from tests.fakes import DOC_ID_ATTR, HashingEmbeddings, make_settings

BASE_URL = "http://gateway:4000/v1"
SERVICE_KEY = "sk-service-key-0123456789"
DEFAULT_ALIASES = ("fast", "smart", "embed")


@dataclass(frozen=True)
class Reply:
    status: int = 200
    json: Any = None
    headers: dict[str, str] = field(default_factory=dict)
    content: bytes | None = None


@dataclass(frozen=True)
class SeenRequest:
    method: str
    url: str
    path: str
    headers: dict[str, str]
    body: Any
    timeout: dict[str, Any] | None


# G7: the JSON keys the seam may send, reviewed once against what the SDKs really emit (observed
# in test_data_gateway_request_shape.py). A library upgrade that starts forwarding another field
# fails the shape test until a human reviews it. `stream` is present on every chat call.
REVIEWED_BODY_KEYS: dict[str, frozenset[str]] = {
    "/chat/completions": frozenset({"messages", "model", "stream", "temperature"}),
    "/embeddings": frozenset({"dimensions", "encoding_format", "input", "model"}),
}
# The advisory class (ADR 0002): request-body fields that steer the Gateway with its own
# credentials or network position. None may ever be sent, whatever the reviewed set says.
FORBIDDEN_BODY_KEYS = frozenset({"api_base", "base_url", "api_key", "model_list", "fallbacks"})
FORBIDDEN_BODY_PREFIXES = ("aws_", "azure_", "vertex_")


def served_headers(alias: str) -> dict[str, str]:
    """The headers a real Gateway adds to say which deployment answered an alias."""
    return {
        "x-litellm-model-group": alias,
        "x-litellm-model-id": f"{alias}-mock-1",
        "x-litellm-model-name": f"mock/{alias}-model",
    }


def shape_violations(seen: "SeenRequest") -> list[str]:
    """Why a recorded model request is outside the reviewed shape (empty when it is inside)."""
    route = next((r for r in REVIEWED_BODY_KEYS if seen.path.endswith(r)), None)
    if route is None:
        return [f"{seen.path}: not a reviewed model route"]
    keys = set(seen.body) if isinstance(seen.body, dict) else set()
    problems: list[str] = []
    if "?" in seen.url:  # a default_query would ride in the URL, outside the body check
        problems.append(f"{seen.path}: query string in the URL")
    if unreviewed := sorted(keys - REVIEWED_BODY_KEYS[route]):
        problems.append(f"{seen.path}: unreviewed keys {unreviewed}")
    forbidden = [
        k for k in keys if k in FORBIDDEN_BODY_KEYS or k.startswith(FORBIDDEN_BODY_PREFIXES)
    ]
    if forbidden:
        problems.append(f"{seen.path}: forbidden keys {sorted(forbidden)}")
    return problems


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(b.get("text", "") for b in content if isinstance(b, dict))
    return ""


class MockGateway:
    def __init__(
        self,
        *,
        dimensions: int = 64,
        model_name: str = "fast-local",
        aliases: tuple[str, ...] = DEFAULT_ALIASES,
        version: str = "1.112.3",
        expected_key: str = SERVICE_KEY,
    ) -> None:
        self.dimensions = dimensions
        self.model_name = model_name
        self.aliases = aliases
        self.version = version
        self.expected_key = expected_key
        self.seen: list[SeenRequest] = []
        self._scripts: dict[str, list[Reply | BaseException | None]] = {}
        self._embedder = HashingEmbeddings(dimensions)

    def set_dimensions(self, dimensions: int) -> None:
        """The width of every embedding answered from now on: what swapping the embedding model
        behind an alias (or moving to another alias) looks like to the service."""
        self.dimensions = dimensions
        self._embedder = HashingEmbeddings(dimensions)

    # ------------------------------------------------------------------ scripting and inspection

    def script(self, path_suffix: str, *outcomes: Reply | BaseException | None) -> None:
        """`None` among the outcomes means "answer normally this time"."""
        self._scripts[path_suffix] = list(outcomes)

    def requests_to(self, path_suffix: str) -> list[SeenRequest]:
        return [seen for seen in self.seen if seen.path.endswith(path_suffix)]

    @property
    def model_calls(self) -> list[SeenRequest]:
        return [s for s in self.seen if s.path.endswith(("/chat/completions", "/embeddings"))]

    # ------------------------------------------------------------------ answering

    def _next_scripted(self, path: str) -> Reply | BaseException | None:
        for suffix, queue in self._scripts.items():
            if path.endswith(suffix) and queue:
                return queue.pop(0) if len(queue) > 1 else queue[0]
        return None  # nothing scripted, or a scripted None: answer normally

    def _default(self, path: str, body: Any, key: str | None) -> Reply:
        if path.endswith("/health/readiness"):
            return Reply(
                json={"status": "healthy", "db": "connected", "litellm_version": self.version}
            )
        if key != self.expected_key:
            return Reply(401, json={"error": {"message": "invalid key", "type": "auth_error"}})
        if path.endswith("/models"):
            return Reply(json={"object": "list", "data": [{"id": a} for a in self.aliases]})
        if path.endswith("/embeddings"):
            inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
            data = [
                {"object": "embedding", "index": i, "embedding": self._embedder._vec(text)}
                for i, text in enumerate(inputs)
            ]
            return Reply(
                json={
                    "object": "list",
                    "model": body["model"],
                    "data": data,
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                },
                headers={"x-litellm-call-id": "call-embed", **served_headers(body["model"])},
            )
        if path.endswith("/chat/completions"):
            return self._chat(body)
        return Reply(404, json={"error": {"message": "no such route", "type": "not_found"}})

    def _chat(self, body: Any) -> Reply:
        last = body["messages"][-1]
        ids = DOC_ID_ATTR.findall(_content_text(last.get("content")))
        answer = f"Per the documents [{ids[0]}] this is the answer." if ids else "No documents."
        headers = {"x-litellm-call-id": "call-chat", **served_headers(body["model"])}
        if body.get("stream"):
            chunks = [
                {"role": "assistant", "content": answer},
                {},
            ]
            lines = []
            for index, delta in enumerate(chunks):
                chunk = {
                    "id": "chatcmpl-1",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": self.model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta,
                            "finish_reason": "stop" if index == len(chunks) - 1 else None,
                        }
                    ],
                }
                lines.append(f"data: {json.dumps(chunk)}\n\n")
            lines.append("data: [DONE]\n\n")
            return Reply(
                content="".join(lines).encode(),
                headers={**headers, "content-type": "text/event-stream"},
            )
        return Reply(
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": self.model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": answer},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
            headers=headers,
        )

    def _handle(
        self,
        method: str,
        url: str,
        path: str,
        headers: dict[str, str],
        content: bytes,
        extensions: Any,
    ) -> Reply | BaseException:
        try:
            body = json.loads(content) if content else None
        except ValueError:
            body = None
        timeout = extensions.get("timeout") if hasattr(extensions, "get") else None
        self.seen.append(SeenRequest(method, url, path, headers, body, timeout))
        scripted = self._next_scripted(path)
        if scripted is not None:
            return scripted
        key = headers.get("authorization", "").removeprefix("Bearer ") or None
        return self._default(path, body, key)

    # ------------------------------------------------------------------ transports

    def _respond(self, lib: Any, request: Any) -> Any:
        outcome = self._handle(
            request.method,
            str(request.url),
            request.url.path,
            {k.lower(): v for k, v in request.headers.items()},
            request.content,
            request.extensions,
        )
        if isinstance(outcome, BaseException):
            raise outcome
        if outcome.content is not None:
            return lib.Response(outcome.status, content=outcome.content, headers=outcome.headers)
        return lib.Response(outcome.status, json=outcome.json, headers=outcome.headers)

    @property
    def transport(self) -> httpx2.MockTransport:
        """For GatewayModelProvider(transport=...): the SDK's HTTP clients."""
        return httpx2.MockTransport(lambda request: self._respond(httpx2, request))

    @property
    def verify_transport(self) -> httpx.MockTransport:
        """For GatewayModelProvider(verify_transport=...): the startup check."""
        return httpx.MockTransport(lambda request: self._respond(httpx, request))


def make_gateway_settings(**overrides: Any) -> Settings:
    """Settings pointing at the mock Gateway (both URL and key, as a deployment has)."""
    values: dict[str, Any] = {"gateway_base_url": BASE_URL, "gateway_api_key": SERVICE_KEY}
    values.update(overrides)
    return make_settings(**values)


def make_provider(gateway: MockGateway, **settings_overrides: Any) -> GatewayModelProvider:
    return GatewayModelProvider(
        make_gateway_settings(**settings_overrides),
        transport=gateway.transport,
        verify_transport=gateway.verify_transport,
    )


def skip_retry_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """The SDK sleeps 0.5 to 8 s between attempts (and ignores `Retry-After: 0`); a test that
    counts attempts must not wait. Patches the SDK's private delay calculation, which a contract
    test in test_data_gateway_client.py would see disappear."""
    monkeypatch.setattr(BaseClient, "_calculate_retry_timeout", lambda *args, **kwargs: 0.0)
