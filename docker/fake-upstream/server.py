"""A tiny OpenAI-compatible stand-in for real chat and embedding models.

This is a deterministic fake upstream used by the demo and CI so the service runs with no cloud
and no GPU. It speaks the three routes the LiteLLM Gateway calls against a model provider
(/v1/models, /v1/embeddings, /v1/chat/completions) and answers the same every run: embeddings are
a hashed bag of words, L2-normalised, chat replies are built only from the last user message. When
that message carries the service's retrieved-context block, the reply quotes each passage and cites
its doc_id, so citations can be followed end to end; otherwise it echoes the message.

It is NOT part of the service, NOT a security boundary, and NOT a model. It never logs request
bodies or headers, and it imposes no auth of its own by design.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MAX_BODY_BYTES = 1024 * 1024  # 1 MiB
MAX_DRAIN_BYTES = 8 * 1024 * 1024  # an oversize body up to this is read and discarded
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
QUOTE_CHARS = 160  # per passage
MAX_QUOTES = 5
# The shape core/safety.wrap_untrusted_context writes (pinned by a test).
_DOCUMENT = re.compile(
    r'<document doc_id="([A-Za-z0-9._-]+)" chunk_id="[^"]*" score="[^"]*">\n(.*?)\n</document>',
    re.DOTALL,
)


def _error(status: int, message: str, error_type: str = "invalid_request_error") -> dict[str, Any]:
    """An OpenAI-style error body. `message` must never echo request input text."""
    return {"error": {"message": message, "type": error_type, "code": str(status)}}


def _embedding_vector(text: str, embed_dim: int) -> list[float]:
    """A deterministic hashed bag of words, L2-normalised.

    Each token is hashed with sha256 (never ``hash()``, which is salted per process) into a bucket;
    shared tokens therefore produce more similar vectors, so cosine scores are meaningful.
    """
    vector = [0.0] * embed_dim
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        bucket = (
            int.from_bytes(hashlib.sha256(token.encode("utf-8")).digest()[:4], "big") % embed_dim
        )
        vector[bucket] += 1.0
    norm = math.sqrt(sum(f * f for f in vector))
    if norm == 0.0:
        bucket = (
            int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big") % embed_dim
        )
        vector[bucket] = 1.0
        norm = 1.0
    return [f / norm for f in vector]


def _collapse(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _answer(content: str) -> str:
    """The reply to `content`: quoted and cited passages when it carries retrieved context."""
    quotes = []
    if "<untrusted_context>" in content:
        for doc_id, text in _DOCUMENT.findall(content)[:MAX_QUOTES]:
            # Brackets in a passage would read as citations: only the doc_id is one.
            quote = _collapse(text).replace("[", "(").replace("]", ")")[:QUOTE_CHARS]
            quotes.append(f'"{quote}" [{doc_id}]')
    if quotes:
        return "FAKE ANSWER (no model ran; quoting the retrieved passages): " + " ".join(quotes)
    return "FAKE ANSWER: " + _collapse(content)[:120]


class FakeUpstreamHandler(BaseHTTPRequestHandler):
    server_version = "fake-upstream/0.1"

    @property
    def _embed_dim(self) -> int:
        return int(self.server.embed_dim)  # type: ignore[attr-defined]

    @property
    def _chat_model(self) -> str:
        return self.server.chat_model  # type: ignore[attr-defined]

    @property
    def _embed_model(self) -> str:
        return self.server.embed_model  # type: ignore[attr-defined]

    # ------------------------------------------------------------------ logging

    def log_message(self, fmt: str, *args: Any) -> None:
        # Only "METHOD PATH STATUS"; never the body or headers.
        sys.stderr.write(f"{self.command} {self.path} {args[1]}\n")

    # ------------------------------------------------------------------ dispatch

    def _send_json(self, status: int, payload: Any, headers: dict[str, str] | None = None) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error(
        self, status: int, message: str, error_type: str = "invalid_request_error"
    ) -> None:
        self._send_json(status, _error(status, message, error_type))

    def _read_body(self) -> Any:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length > MAX_BODY_BYTES:
            # Read and discard the body before answering. Replying first and closing while the
            # client is still sending makes the client see a broken pipe instead of the 413.
            # Bodies past the drain cap are not read; the connection is closed after the reply.
            if length <= MAX_DRAIN_BYTES:
                remaining = length
                while remaining > 0:
                    chunk = self.rfile.read(min(remaining, 64 * 1024))
                    if not chunk:
                        break
                    remaining -= len(chunk)
            self.close_connection = True
            self._send_error(413, "request body too large")
            return None
        raw = self.rfile.read(length) if length else b""
        if not raw:
            return None
        try:
            return json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            self._send_error(400, "invalid JSON body")
            return None

    def do_GET(self) -> None:
        if self.path == "/v1/models":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {"id": self._chat_model, "object": "model"},
                        {"id": self._embed_model, "object": "model"},
                    ],
                },
            )
            return
        self._send_error(404, "not found", "not_found_error")

    def do_POST(self) -> None:
        if self.path == "/v1/embeddings":
            self._handle_embeddings()
            return
        if self.path == "/v1/chat/completions":
            self._handle_chat()
            return
        self._send_error(404, "not found", "not_found_error")

    # ------------------------------------------------------------------ embeddings

    def _handle_embeddings(self) -> None:
        body = self._read_body()
        if body is None:
            return  # error already sent
        if not isinstance(body, dict):
            self._send_error(400, "invalid JSON body")
            return
        model = body.get("model")
        if model != self._embed_model:
            self._send_error(404, f"model '{model}' not found")
            return
        if body.get("dimensions") is not None and body.get("dimensions") != self._embed_dim:
            self._send_error(400, "requested dimensions do not match the model")
            return
        raw_input = body.get("input")
        inputs = raw_input if isinstance(raw_input, list) else [raw_input]
        if not inputs or any(not isinstance(t, str) or not t for t in inputs):
            self._send_error(400, "input must be a non-empty string or list of strings")
            return
        data = [
            {
                "object": "embedding",
                "index": i,
                "embedding": _embedding_vector(text, self._embed_dim),
            }
            for i, text in enumerate(inputs)
        ]
        self._send_json(
            200,
            {
                "object": "list",
                "model": model,
                "data": data,
                "usage": {"prompt_tokens": sum(len(t.split()) for t in inputs), "total_tokens": 0},
            },
        )

    # ------------------------------------------------------------------ chat

    def _handle_chat(self) -> None:
        body = self._read_body()
        if body is None:
            return  # error already sent
        if not isinstance(body, dict):
            self._send_error(400, "invalid JSON body")
            return
        model = body.get("model")
        if model != self._chat_model:
            self._send_error(404, f"model '{model}' not found")
            return
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_error(400, "messages must be a non-empty list")
            return
        last = messages[-1]
        content = last.get("content") if isinstance(last, dict) else None
        if not isinstance(content, str):
            content = ""
        answer = _answer(content)

        if body.get("stream"):
            self._stream_chat(model, answer)
        else:
            self._send_json(
                200,
                {
                    "id": "chatcmpl-fake",
                    "object": "chat.completion",
                    "created": 0,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": answer},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": len(_collapse(content).split()),
                        "completion_tokens": len(answer.split()),
                        "total_tokens": len(_collapse(content).split()) + len(answer.split()),
                    },
                },
            )

    def _stream_chat(self, model: str, answer: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        words = answer.split()
        for word in words:
            chunk = {
                "id": "chatcmpl-fake",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": word + " "},
                        "finish_reason": None,
                    }
                ],
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        final = {
            "id": "chatcmpl-fake",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        self.wfile.write(f"data: {json.dumps(final)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


class FakeUpstreamServer(ThreadingHTTPServer):
    # The default backlog of 5 resets connections when a client opens a burst of them.
    request_queue_size = 128


def _validate_host(host: str, allow_non_loopback: bool) -> None:
    if not allow_non_loopback and host not in _LOOPBACK_HOSTS:
        raise ValueError("refusing to bind a non-loopback host without --allow-non-loopback")


def build_server(
    host: str = "127.0.0.1",
    port: int = 8099,
    embed_dim: int = 1024,
    chat_model: str = "fake-chat",
    embed_model: str = "fake-embed",
) -> ThreadingHTTPServer:
    """Instantiate (but do not serve) the fake upstream; port 0 requests an ephemeral port."""
    _validate_host(host, allow_non_loopback=False)
    server = FakeUpstreamServer((host, port), FakeUpstreamHandler)
    server.embed_dim = embed_dim  # type: ignore[attr-defined]
    server.chat_model = chat_model  # type: ignore[attr-defined]
    server.embed_model = embed_model  # type: ignore[attr-defined]
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic fake OpenAI-compatible upstream")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8099)
    parser.add_argument("--embed-dim", type=int, default=1024)
    parser.add_argument("--chat-model", default="fake-chat")
    parser.add_argument("--embed-model", default="fake-embed")
    parser.add_argument("--allow-non-loopback", action="store_true")
    args = parser.parse_args()

    _validate_host(args.host, args.allow_non_loopback)
    server = FakeUpstreamServer((args.host, args.port), FakeUpstreamHandler)
    server.embed_dim = args.embed_dim  # type: ignore[attr-defined]
    server.chat_model = args.chat_model  # type: ignore[attr-defined]
    server.embed_model = args.embed_model  # type: ignore[attr-defined]
    print(f"fake-upstream listening on {args.host}:{args.port}", file=sys.stderr)
    server.serve_forever()


if __name__ == "__main__":
    main()
