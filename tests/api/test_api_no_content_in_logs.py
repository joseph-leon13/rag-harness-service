"""No question, answer, document or prompt text may reach a log record, at any level.

End-to-end proof over the real app and the mock Gateway: three unique canaries ride the document,
the question and the answer through the full pipeline, and none may appear in any log record's
message or args (for /rag/query and /rag/query/stream). The spans must still be emitted, so the
assertion cannot pass vacuously.
"""

import json
import logging

import pytest

from tests.api.apihelpers import ApiRig
from tests.api.conftest import RigFactory
from tests.fakes import auth_header
from tests.gatewaymock import (
    DEFAULT_ALIASES,
    MockGateway,
    Reply,
    make_provider,
    skip_retry_backoff,
)

QUERY = "/api/v1/rag/query"
STREAM = "/api/v1/rag/query/stream"

DOC_CANARY = "CANARY-DOC-7f3a"
QUESTION_CANARY = "CANARY-QUESTION-91bc"
ANSWER_CANARY = "CANARY-ANSWER-55de"

# High-confidence pair (shared tokens keep the HITL cosine above threshold) so the turn reaches
# synthesize and actually calls the chat model, with the canaries woven in.
DOC = b"the retention policy keeps invoices for seven years " + DOC_CANARY.encode()
QUESTION = f"how long does the retention policy keep invoices {QUESTION_CANARY}"


@pytest.fixture(autouse=True)
def _no_retry_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    skip_retry_backoff(monkeypatch)


async def _build(
    make_rig: RigFactory, gateway: MockGateway | None = None, **settings
) -> tuple[ApiRig, MockGateway]:
    gateway = gateway or MockGateway(dimensions=256, aliases=(*DEFAULT_ALIASES, "smart2"))
    rig = await make_rig(models=make_provider(gateway, **settings), **settings)
    return rig, gateway


def _chat_json_reply(text: str) -> Reply:
    return Reply(
        json={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
        }
    )


def _chat_stream_reply(text: str) -> Reply:
    chunks = [{"role": "assistant", "content": text}, {}]
    lines = []
    for index, delta in enumerate(chunks):
        chunk = {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "m",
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
        headers={"content-type": "text/event-stream"},
    )


async def test_no_content_reaches_any_log_record(make_rig, caplog):
    rig, gateway = await _build(make_rig)
    caplog.set_level(logging.DEBUG)
    caplog.clear()

    # ingest a document that carries the doc canary
    await rig.seed(DOC)

    # query with a question carrying the question canary; the mock Gateway answers with the answer
    gateway.script("/chat/completions", _chat_json_reply(ANSWER_CANARY))
    response = await rig.client.post(QUERY, headers=auth_header(), json={"question": QUESTION})
    assert response.status_code == 200

    # streamed query, same canaries
    gateway.script("/chat/completions", _chat_stream_reply(ANSWER_CANARY))
    stream = await rig.client.post(STREAM, headers=auth_header(), json={"question": QUESTION})
    assert stream.status_code == 200

    # the spans were actually emitted, so the no-content assertion cannot pass vacuously
    span_starts = sum(
        1 for record in caplog.records if "span_start name=rag.turn" in record.getMessage()
    )
    assert span_starts >= 2  # one for the query, one for the stream

    canaries = (DOC_CANARY, QUESTION_CANARY, ANSWER_CANARY)
    for record in caplog.records:
        message = record.getMessage()
        args = " ".join(repr(arg) for arg in record.args) if record.args else ""
        for canary in canaries:
            assert canary not in message, (record.name, message)
            assert canary not in args, (record.name, args)
