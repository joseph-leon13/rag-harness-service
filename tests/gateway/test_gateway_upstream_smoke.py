"""Real-model smoke test through the Gateway: the local profile (ADR 0002 manual checklist).

Needs the Gateway (RAG_TEST_GATEWAY_URL and RAG_TEST_GATEWAY_API_KEY, see tests/gatewaytest.py) AND
the real models behind it: start the inference servers and the tunnel (gateway.env.example) first.
Skipped unless `-m upstream` is given. Calls are tiny (a few tokens), so the run is fast and, on
the local profile, free. It checks plumbing only; the local models are development stand-ins and no
quality number comes from them.
"""

import json
from typing import Any

import httpx
import pytest

pytestmark = pytest.mark.upstream

CHAT_ALIASES = ("fast", "smart")
EMBEDDING_ALIAS = "embed"
# BGE-M3, the model `embed` names in docker/litellm/config.yaml. A new embedding model means a new
# alias (embedding aliases are frozen), so this width changes only together with that alias.
EMBEDDING_WIDTH = 1024


def chat_body(alias: str, *, stream: bool = False) -> dict[str, object]:
    return {
        "model": alias,
        "messages": [{"role": "user", "content": "Reply with the single word OK."}],
        "max_tokens": 8,
        "stream": stream,
    }


@pytest.mark.parametrize("alias", CHAT_ALIASES)
def test_u1_each_chat_alias_answers(gateway: httpx.Client, alias: str) -> None:
    response = gateway.post("/v1/chat/completions", json=chat_body(alias))
    assert response.status_code == 200, response.status_code
    body = response.json()
    assert body["model"] == alias  # the Gateway reports the alias, never the provider model id
    assert body["choices"][0]["message"]["content"].strip()


def test_u2_embeddings_have_the_configured_width(gateway: httpx.Client) -> None:
    response = gateway.post(
        "/v1/embeddings", json={"model": EMBEDDING_ALIAS, "input": ["lighthouse", "harbor"]}
    )
    assert response.status_code == 200, response.status_code
    vectors = [item["embedding"] for item in response.json()["data"]]
    assert [len(vector) for vector in vectors] == [EMBEDDING_WIDTH, EMBEDDING_WIDTH]


def test_u3_a_dimensions_parameter_is_rejected_for_this_embedding_model(
    gateway: httpx.Client,
) -> None:
    """Why EMBEDDING_DIMENSIONS must stay unset on the local profile (ADR 0002, item 3)."""
    response = gateway.post(
        "/v1/embeddings",
        json={"model": EMBEDDING_ALIAS, "input": ["lighthouse"], "dimensions": 512},
    )
    assert response.status_code == 400, response.status_code


def test_u4_a_streamed_chat_sends_delta_chunks_then_done(gateway: httpx.Client) -> None:
    chunks: list[dict[str, Any]] = []
    done = False
    with gateway.stream(
        "POST", "/v1/chat/completions", json=chat_body(CHAT_ALIASES[0], stream=True)
    ) as response:
        assert response.status_code == 200, response.status_code
        assert response.headers["content-type"].startswith("text/event-stream")
        for line in response.iter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[len("data:") :].strip()
            if payload == "[DONE]":
                done = True
                break
            chunks.append(json.loads(payload))
    assert done
    assert chunks
    assert all(chunk["object"] == "chat.completion.chunk" for chunk in chunks)
    text = "".join(
        str(chunk["choices"][0]["delta"].get("content") or "")
        for chunk in chunks
        if chunk["choices"]
    )
    assert text.strip()


def test_u5_each_response_names_the_real_model_behind_the_alias(gateway: httpx.Client) -> None:
    """Benchmark results record the model from these headers (gateway/served_models.py)."""
    from rag_harness_service.gateway.served_models import served_model_from_headers

    response = gateway.post("/v1/embeddings", json={"model": EMBEDDING_ALIAS, "input": ["harbor"]})
    assert response.status_code == 200, response.status_code
    served = served_model_from_headers(response.headers)
    assert served is not None
    assert served.alias == EMBEDDING_ALIAS
    assert served.model_name != EMBEDDING_ALIAS  # the provider model, not the alias again
    assert served.model_id
