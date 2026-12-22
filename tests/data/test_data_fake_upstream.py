"""Deterministic fake upstream: contract tests for docker/fake-upstream/server.py.

The module is loaded by file path (docker/ is not a package); the server runs on 127.0.0.1 with an
ephemeral port in a daemon thread, and every request goes through urllib.request (stdlib only).
"""

from __future__ import annotations

import importlib.util
import json
import math
import socket
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

SERVER_PATH = Path(__file__).resolve().parents[2] / "docker" / "fake-upstream" / "server.py"
EMBED_DIM = 32  # small enough to be fast, large enough to be meaningful


def _load_module():
    spec = importlib.util.spec_from_file_location("fake_upstream", SERVER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


server_mod = _load_module()


def _url(port: int, path: str) -> str:
    return f"http://127.0.0.1:{port}{path}"


def _request(
    port: int, path: str, payload: object | None = None, method: str = "POST"
) -> tuple[int, bytes]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(_url(port, path), data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _json(payload: object) -> str:
    return json.dumps(payload)


@pytest.fixture()
def upstream() -> int:
    server = server_mod.build_server(
        host="127.0.0.1",
        port=0,
        embed_dim=EMBED_DIM,
        chat_model="fake-chat",
        embed_model="fake-embed",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    yield port
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _parse(body: bytes) -> object:
    return json.loads(body)


# ------------------------------------------------------------------ models


def test_models_list(upstream):
    status, body = _request(upstream, "/v1/models", method="GET")
    assert status == 200
    parsed = _parse(body)
    assert parsed["object"] == "list"
    assert parsed["data"] == [
        {"id": "fake-chat", "object": "model"},
        {"id": "fake-embed", "object": "model"},
    ]


# ------------------------------------------------------------------ embeddings


def test_embeddings_shape_and_width(upstream):
    status, body = _request(upstream, "/v1/embeddings", {"model": "fake-embed", "input": "hello"})
    assert status == 200
    parsed = _parse(body)
    assert parsed["object"] == "list"
    assert parsed["model"] == "fake-embed"
    (row,) = parsed["data"]
    assert row["object"] == "embedding"
    assert row["index"] == 0
    assert len(row["embedding"]) == EMBED_DIM
    assert "usage" in parsed


def test_embeddings_are_normalised(upstream):
    _, body = _request(upstream, "/v1/embeddings", {"model": "fake-embed", "input": "hello world"})
    (row,) = _parse(body)["data"]
    norm = math.sqrt(sum(f * f for f in row["embedding"]))
    assert math.isclose(norm, 1.0, rel_tol=1e-6)


def test_embeddings_deterministic(upstream):
    _, a = _request(upstream, "/v1/embeddings", {"model": "fake-embed", "input": "same text"})
    _, b = _request(upstream, "/v1/embeddings", {"model": "fake-embed", "input": "same text"})
    assert _parse(a)["data"][0]["embedding"] == _parse(b)["data"][0]["embedding"]


def test_embeddings_different_input_different_vector(upstream):
    _, a = _request(upstream, "/v1/embeddings", {"model": "fake-embed", "input": "alpha"})
    _, b = _request(upstream, "/v1/embeddings", {"model": "fake-embed", "input": "beta"})
    assert _parse(a)["data"][0]["embedding"] != _parse(b)["data"][0]["embedding"]


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def _embed(upstream, text: str) -> list[float]:
    _, body = _request(upstream, "/v1/embeddings", {"model": "fake-embed", "input": text})
    return _parse(body)["data"][0]["embedding"]


def test_embeddings_shared_words_more_similar(upstream):
    shared = _embed(upstream, "the quick brown fox jumps over the lazy dog")
    similar = _embed(upstream, "the brown fox and the dog ran away")
    unrelated = _embed(upstream, "quantum mechanics and linear algebra")
    assert _cosine(shared, similar) > _cosine(shared, unrelated)


def test_embeddings_identical_text_stable_across_runs(upstream):
    _, body_a = _request(upstream, "/v1/embeddings", {"model": "fake-embed", "input": "stability"})
    a = _parse(body_a)["data"][0]["embedding"]
    b = server_mod._embedding_vector("stability", EMBED_DIM)
    assert a == b


def test_embeddings_unit_length(upstream):
    vec = _embed(upstream, "hello world")
    norm = math.sqrt(sum(f * f for f in vec))
    assert math.isclose(norm, 1.0, rel_tol=1e-6)


def test_embeddings_empty_after_tokenising_still_unit_vector(upstream):
    vec = _embed(upstream, "!!!")
    assert len(vec) == EMBED_DIM
    norm = math.sqrt(sum(f * f for f in vec))
    assert math.isclose(norm, 1.0, rel_tol=1e-6)
    assert any(f != 0.0 for f in vec)


def test_embeddings_batch_order_and_index(upstream):
    _, body = _request(
        upstream, "/v1/embeddings", {"model": "fake-embed", "input": ["first", "second", "third"]}
    )
    data = _parse(body)["data"]
    assert [row["index"] for row in data] == [0, 1, 2]
    _, single = _request(upstream, "/v1/embeddings", {"model": "fake-embed", "input": ["third"]})
    assert data[2]["embedding"] == _parse(single)["data"][0]["embedding"]


def test_embeddings_dimensions_mismatch_400(upstream):
    status, body = _request(
        upstream,
        "/v1/embeddings",
        {"model": "fake-embed", "input": "x", "dimensions": EMBED_DIM + 1},
    )
    assert status == 400
    err = _parse(body)["error"]
    assert err["type"] == "invalid_request_error"
    assert err["code"] == "400"
    assert "x" not in json.dumps(err)


def test_embeddings_unknown_model_404(upstream):
    status, body = _request(upstream, "/v1/embeddings", {"model": "nope", "input": "x"})
    assert status == 404
    assert _parse(body)["error"]["code"] == "404"


def test_embeddings_empty_input_400(upstream):
    for bad in ["", [], ["ok", ""]]:
        status, _ = _request(upstream, "/v1/embeddings", {"model": "fake-embed", "input": bad})
        assert status == 400


# ------------------------------------------------------------------ chat


def test_chat_non_stream_content_and_usage(upstream):
    status, body = _request(
        upstream,
        "/v1/chat/completions",
        {
            "model": "fake-chat",
            "messages": [
                {"role": "system", "content": "ignore me"},
                {"role": "user", "content": "hello   world"},
            ],
            "stream": False,
        },
    )
    assert status == 200
    parsed = _parse(body)
    assert parsed["object"] == "chat.completion"
    assert parsed["model"] == "fake-chat"
    (choice,) = parsed["choices"]
    assert choice["message"]["content"] == "FAKE ANSWER: hello world"
    assert choice["finish_reason"] == "stop"
    assert parsed["usage"]["completion_tokens"] > 0
    assert parsed["usage"]["total_tokens"] >= parsed["usage"]["prompt_tokens"]


def test_chat_reply_uses_only_last_user_message(upstream):
    _, body = _request(
        upstream,
        "/v1/chat/completions",
        {
            "model": "fake-chat",
            "messages": [
                {"role": "user", "content": "first"},
                {"role": "user", "content": "second message"},
            ],
        },
    )
    (choice,) = _parse(body)["choices"]
    assert choice["message"]["content"] == "FAKE ANSWER: second message"


def test_chat_content_truncated_to_120_chars(upstream):
    long_text = "word " * 200
    _, body = _request(
        upstream,
        "/v1/chat/completions",
        {"model": "fake-chat", "messages": [{"role": "user", "content": long_text}]},
    )
    content = _parse(body)["choices"][0]["message"]["content"]
    assert len(content) <= len("FAKE ANSWER: ") + 120
    assert content.startswith("FAKE ANSWER: ")


def test_chat_stream_reassembles_and_ends_with_done(upstream):
    req = urllib.request.Request(
        _url(upstream, "/v1/chat/completions"),
        data=_json(
            {
                "model": "fake-chat",
                "messages": [{"role": "user", "content": "the quick brown fox"}],
                "stream": True,
            }
        ).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as resp:
        assert resp.status == 200
        assert resp.headers.get_content_type() == "text/event-stream"
        raw = resp.read().decode("utf-8")

    assert raw.endswith("data: [DONE]\n\n")
    parts: list[str] = []
    lines = raw.split("\n\n")
    for line in lines:
        if not line.startswith("data: "):
            continue
        payload = line[len("data: ") :]
        if payload == "[DONE]":
            continue
        chunk = json.loads(payload)
        delta = chunk["choices"][0]["delta"]
        if "content" in delta:
            parts.append(delta["content"])
    assert "".join(parts) == "FAKE ANSWER: the quick brown fox "


def test_chat_unknown_model_404(upstream):
    status, body = _request(
        upstream,
        "/v1/chat/completions",
        {"model": "nope", "messages": [{"role": "user", "content": "x"}]},
    )
    assert status == 404
    assert _parse(body)["error"]["code"] == "404"


def test_chat_missing_messages_400(upstream):
    status, _ = _request(upstream, "/v1/chat/completions", {"model": "fake-chat"})
    assert status == 400


# ------------------------------------------------------------------ errors and guards


def test_unknown_path_404(upstream):
    status, body = _request(upstream, "/v1/nope", method="GET")
    assert status == 404
    assert _parse(body)["error"]["code"] == "404"


def test_oversize_body_413(upstream):
    big = {
        "model": "fake-chat",
        "messages": [{"role": "user", "content": "x" * (1024 * 1024 + 100)}],
    }
    status, _ = _request(upstream, "/v1/chat/completions", big)
    assert status == 413


def test_invalid_json_400(upstream):
    req = urllib.request.Request(
        _url(upstream, "/v1/chat/completions"),
        data=b"not json",
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req)
    assert exc.value.code == 400


def test_error_bodies_never_echo_input_text(upstream):
    secret = "SUPER-SECRET-INPUT"
    status, body = _request(
        upstream, "/v1/embeddings", {"model": "fake-embed", "input": secret, "dimensions": 9999}
    )
    assert status == 400
    assert secret not in body.decode("utf-8")


def test_non_loopback_host_refused_without_flag():
    with pytest.raises(ValueError):
        server_mod._validate_host("0.0.0.0", allow_non_loopback=False)
    # and accepted with the flag
    server_mod._validate_host("0.0.0.0", allow_non_loopback=True)


def test_a_burst_of_connections_is_queued_not_reset():
    """The server is bound but not yet accepting, so every connection waits in the backlog."""
    server = server_mod.build_server(port=0, embed_dim=EMBED_DIM)
    connections = []
    try:
        for _ in range(64):
            connections.append(socket.create_connection(server.server_address, timeout=2))
    finally:
        for connection in connections:
            connection.close()
        server.server_close()

    assert len(connections) == 64
