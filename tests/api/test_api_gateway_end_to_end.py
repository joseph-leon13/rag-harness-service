"""A1: the whole service through the REAL GatewayModelProvider over a mock Gateway.

The closest evidence to a live Gateway without one: an ingest job, a query, a streamed query, an
approval resume and a rewind run through create_app, the real graph and the real seam; only the
HTTP transport is mocked. It proves what no fake provider can: every model request carries the
trace id the service stores (x-litellm-trace-id == TraceRecord.trace_id, or the ingest job id),
the bearer is the service key, embeddings ask for float, request bodies stay inside the reviewed
key set, and vectors are stored under the alias identity. Also U6/U7 and the service-level 502s.
"""

import asyncio
import gc
import logging

import httpx2
import pytest

from rag_harness_service.core.observability import current_trace_id
from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.schemas.rag import QueryRequest
from tests.api.apihelpers import (
    HIGH_CONFIDENCE_DOC,
    HIGH_CONFIDENCE_QUESTION,
    LOW_CONFIDENCE_DOC,
    LOW_CONFIDENCE_QUESTION,
    parse_sse,
)
from tests.api.conftest import RigFactory
from tests.authzhelpers import scope_allowing
from tests.fakes import auth_header
from tests.gatewaymock import (
    DEFAULT_ALIASES,
    SERVICE_KEY,
    MockGateway,
    Reply,
    make_provider,
    shape_violations,
    skip_retry_backoff,
)

QUERY = "/api/v1/rag/query"
STREAM = "/api/v1/rag/query/stream"
HEADER = "x-litellm-trace-id"


@pytest.fixture(autouse=True)
def _no_retry_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    skip_retry_backoff(monkeypatch)


async def build(make_rig: RigFactory, gateway: MockGateway | None = None, **settings):
    # width 256 = the hashing embedder of the fakes, so the HITL cosine fixtures hold; `smart2` is
    # an extra chat alias some tests allow
    gateway = gateway or MockGateway(dimensions=256, aliases=(*DEFAULT_ALIASES, "smart2"))
    rig = await make_rig(models=make_provider(gateway, **settings), **settings)
    return rig, gateway


async def ask(rig, question: str = HIGH_CONFIDENCE_QUESTION, **body):
    return await rig.client.post(QUERY, headers=auth_header(), json={"question": question, **body})


def trace_ids(gateway: MockGateway, suffix: str | None = None) -> list[str | None]:
    calls = gateway.requests_to(suffix) if suffix else gateway.model_calls
    return [seen.headers.get(HEADER) for seen in calls]


def assert_every_request_is_clean(gateway: MockGateway) -> None:
    assert gateway.model_calls
    for seen in gateway.model_calls:
        assert seen.url.startswith("http://gateway:4000/v1/")
        assert seen.headers["authorization"] == f"Bearer {SERVICE_KEY}"
        assert shape_violations(seen) == [], seen.body
        if seen.path.endswith("/embeddings"):
            assert seen.body["encoding_format"] == "float"


# ---- startup ------------------------------------------------------------------------------


async def test_the_lifespan_verified_the_gateway_with_the_service_key(make_rig):
    rig, gateway = await build(make_rig)

    readiness, models = gateway.seen
    assert readiness.path == "/health/readiness" and "authorization" not in readiness.headers
    assert models.path == "/v1/models"
    assert models.headers["authorization"] == f"Bearer {SERVICE_KEY}"
    assert rig.container.models is rig.models


# ---- ingest and query ---------------------------------------------------------------------


async def test_a1_ingest_job_then_query_carry_their_trace_ids_and_store_under_the_alias(make_rig):
    rig, gateway = await build(make_rig)

    accepted = await rig.ingest(HIGH_CONFIDENCE_DOC)
    job_id, doc_id = accepted.json()["job_id"], accepted.json()["doc_id"]

    # ingest: every embedding request carries the JOB id
    ingest_ids = trace_ids(gateway, "/embeddings")
    assert ingest_ids and set(ingest_ids) == {job_id}
    assert (await rig.client.get(f"/api/v1/rag/ingest/{job_id}", headers=auth_header())).json()[
        "status"
    ] == "completed"
    # vectors are stored under the alias identity (nothing else), at the Gateway's width
    vectors = rig.container.vectors
    probe = gateway._embedder._vec(HIGH_CONFIDENCE_QUESTION)
    kwargs = {"scope": scope_allowing("tenant-a", frozenset(Classification)), "top_k": 5}
    assert await vectors.search("tenant-a", probe, embedding_model="embed", **kwargs)
    assert not await vectors.search("tenant-a", probe, embedding_model="embed-other", **kwargs)

    gateway.seen.clear()
    response = await ask(rig)

    body = response.json()
    assert response.status_code == 200 and body["status"] == "answered"
    assert body["citations"] == [doc_id]
    trace = await rig.container.traces.get("tenant-a", body["trace_id"])
    assert trace is not None and trace.trace_id == body["trace_id"]
    assert trace.model_alias == "smart" and trace.model_id == "fast-local"
    # query: the query embedding AND the chat call carry the trace id the TraceRecord stores
    assert [seen.path.rsplit("/", 1)[1] for seen in gateway.model_calls] == [
        "embeddings",
        "completions",
    ]
    assert set(trace_ids(gateway)) == {trace.trace_id}
    assert_every_request_is_clean(gateway)


async def test_a1_every_model_request_of_the_whole_run_is_clean_and_in_scope(make_rig):
    rig, gateway = await build(make_rig)

    await rig.seed(HIGH_CONFIDENCE_DOC)
    await ask(rig)
    await ask(rig, thread_id="second")

    assert_every_request_is_clean(gateway)
    assert None not in trace_ids(gateway)  # no model call ever happens outside a scope
    assert len(set(trace_ids(gateway))) == 3  # one job + two turns


async def test_a1_the_chat_model_alias_is_the_requested_alias_never_a_user_string(make_rig):
    rig, gateway = await build(make_rig, chat_aliases_allowed=("smart2",))
    await rig.seed(HIGH_CONFIDENCE_DOC)

    await ask(rig, model_alias="smart2")

    chat = gateway.requests_to("/chat/completions")[0]
    assert chat.body["model"] == "smart2"
    assert gateway.requests_to("/embeddings")[-1].body["model"] == "embed"


async def test_a_retrieval_only_lookup_carries_its_own_fresh_trace_id(make_rig):
    rig, gateway = await build(make_rig)
    await rig.seed(HIGH_CONFIDENCE_DOC)
    gateway.seen.clear()
    rag = rig.app.state.rag

    await rag.retrieve_only(_identity(), HIGH_CONFIDENCE_QUESTION)
    await rag.retrieve_only(_identity(), HIGH_CONFIDENCE_QUESTION)

    ids = trace_ids(gateway)
    assert len(ids) == 2 and None not in ids and ids[0] != ids[1]


# ---- streaming ----------------------------------------------------------------------------


async def test_a1_a_streamed_turn_carries_the_trace_id_of_its_final_event(make_rig):
    rig, gateway = await build(make_rig)
    await rig.seed(HIGH_CONFIDENCE_DOC)
    gateway.seen.clear()

    response = await rig.client.post(
        STREAM, headers=auth_header(), json={"question": HIGH_CONFIDENCE_QUESTION}
    )

    frames = parse_sse(response.text)
    assert [name for name, _ in frames][-1] == "final"
    final = frames[-1][1]
    assert final["status"] == "answered" and final["trace_id"]
    assert set(trace_ids(gateway)) == {final["trace_id"]}
    chat = gateway.requests_to("/chat/completions")[0]
    assert chat.body["stream"] is True
    assert_every_request_is_clean(gateway)


def _identity():
    return Identity(tenant_id="tenant-a", user_id="user-1", clearance=Classification.INTERNAL)


async def test_an_abandoned_stream_leaks_no_scope_and_no_finaliser_error(make_rig, caplog):
    # asyncio finalises an abandoned async generator from a fresh task, i.e. another Context: a
    # ContextVar token reset there raises ValueError. The scope lives in the producer task that
    # owns the whole iteration, so abandoning the stream is clean.
    rig, gateway = await build(make_rig)
    await rig.seed(HIGH_CONFIDENCE_DOC)
    caplog.set_level(logging.DEBUG)
    stream = await rig.app.state.rag.open_stream(
        _identity(), QueryRequest(question=HIGH_CONFIDENCE_QUESTION)
    )

    await anext(stream)
    del stream
    gc.collect()
    await asyncio.sleep(0.05)  # the loop runs the generator finaliser now

    assert current_trace_id() is None
    assert "asynchronous generator" not in caplog.text and "ValueError" not in caplog.text
    # and the producer task is gone: nothing keeps calling the Gateway
    assert not [t for t in asyncio.all_tasks() if t.get_name().startswith("rag-stream-")]


# ---- resume and rewind --------------------------------------------------------------------


async def test_a1_a_resumed_turn_keeps_the_trace_id_of_the_turn_it_resumes(make_rig):
    rig, gateway = await build(make_rig)
    await rig.seed(LOW_CONFIDENCE_DOC)
    gateway.seen.clear()

    first = await ask(rig, LOW_CONFIDENCE_QUESTION, thread_id="hitl")
    assert first.json()["status"] == "awaiting_approval" and first.json()["trace_id"] is None
    resumed = await rig.client.post(
        "/api/v1/rag/threads/hitl/resume", headers=auth_header(), json={"approved": True}
    )

    answered = resumed.json()
    assert answered["status"] == "answered"
    assert set(trace_ids(gateway)) == {answered["trace_id"]}  # query embedding AND chat: one id
    assert len(gateway.model_calls) == 2
    assert_every_request_is_clean(gateway)


async def checkpoint_before_synthesis(rig, thread_id: str) -> str:
    listing = await rig.client.get(
        f"/api/v1/rag/threads/{thread_id}/checkpoints", headers=auth_header()
    )
    return next(
        c["checkpoint_id"]
        for c in listing.json()["checkpoints"]
        if c["next_nodes"] == ["synthesize"]
    )


async def test_a1_a_replay_and_a_fork_carry_their_own_new_trace_ids(make_rig):
    rig, gateway = await build(make_rig)
    await rig.seed(HIGH_CONFIDENCE_DOC)
    original = (await ask(rig, thread_id="rw")).json()
    checkpoint = await checkpoint_before_synthesis(rig, "rw")
    url = "/api/v1/rag/threads/rw/rewind"

    gateway.seen.clear()
    replay = (
        await rig.client.post(url, headers=auth_header(), json={"checkpoint_id": checkpoint})
    ).json()
    replay_ids = set(trace_ids(gateway))
    gateway.seen.clear()
    fork = (
        await rig.client.post(
            url,
            headers=auth_header(),
            json={"checkpoint_id": checkpoint, "question": HIGH_CONFIDENCE_QUESTION},
        )
    ).json()
    fork_ids = set(trace_ids(gateway))

    assert replay["trace_id"] != original["trace_id"] and replay_ids == {replay["trace_id"]}
    assert fork["trace_id"] not in (original["trace_id"], replay["trace_id"])
    assert fork_ids == {fork["trace_id"]}


async def test_resume_rechecks_the_alias_the_checkpoint_carries(make_rig):
    rig, gateway = await build(make_rig, chat_aliases_allowed=("smart2",))
    await rig.seed(LOW_CONFIDENCE_DOC)
    first = await ask(rig, LOW_CONFIDENCE_QUESTION, thread_id="alias", model_alias="smart2")
    assert first.json()["status"] == "awaiting_approval"
    rig.container.settings.chat_aliases_allowed = ()  # the operator removed the alias since
    gateway.seen.clear()

    resumed = await rig.client.post(
        "/api/v1/rag/threads/alias/resume", headers=auth_header(), json={"approved": True}
    )

    assert resumed.status_code == 422 and resumed.json()["error"]["code"] == "UNKNOWN_MODEL_ALIAS"
    assert gateway.model_calls == []  # refused before any model call


async def test_rewind_replay_rechecks_the_alias_the_checkpoint_carries(make_rig):
    rig, gateway = await build(make_rig, chat_aliases_allowed=("smart2",))
    await rig.seed(HIGH_CONFIDENCE_DOC)
    await ask(rig, thread_id="alias2", model_alias="smart2")
    checkpoint = await checkpoint_before_synthesis(rig, "alias2")
    rig.container.settings.chat_aliases_allowed = ()
    gateway.seen.clear()

    replay = await rig.client.post(
        "/api/v1/rag/threads/alias2/rewind",
        headers=auth_header(),
        json={"checkpoint_id": checkpoint},
    )

    assert replay.status_code == 422 and replay.json()["error"]["code"] == "UNKNOWN_MODEL_ALIAS"
    assert gateway.model_calls == []


# ---- the service result of the provider failures (U1, U2, U4, U7) --------------------------


async def test_u4_an_unknown_alias_in_a_request_never_reaches_the_transport(make_rig):
    rig, gateway = await build(make_rig)
    await rig.seed(HIGH_CONFIDENCE_DOC)
    gateway.seen.clear()

    response = await ask(rig, model_alias="nope")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "UNKNOWN_MODEL_ALIAS"
    assert gateway.seen == []  # zero Gateway requests of any kind


async def test_u1_a_dead_gateway_is_a_502_with_kind_unreachable_and_no_secret(make_rig, caplog):
    rig, gateway = await build(make_rig)
    await rig.seed(HIGH_CONFIDENCE_DOC)
    gateway.seen.clear()
    gateway.script("/embeddings", httpx2.ConnectError(f"cannot reach {SERVICE_KEY}"))
    caplog.set_level(logging.DEBUG)

    response = await ask(rig)

    error = response.json()["error"]
    assert response.status_code == 502 and error["code"] == "UPSTREAM_MODEL_ERROR"
    assert error["details"] == {"alias": "embed", "kind": "unreachable"}
    assert SERVICE_KEY not in response.text and SERVICE_KEY not in caplog.text
    assert "gateway:4000" not in caplog.text  # the HTTP libraries' per-call URL line is quiet
    assert len(gateway.requests_to("/embeddings")) == 3  # MODEL_MAX_ATTEMPTS, one failure counted


@pytest.mark.parametrize("status", [401, 403])
async def test_u2_a_rejected_key_is_a_502_with_kind_rejected_and_an_error_log(
    make_rig, status, caplog
):
    rig, gateway = await build(make_rig)
    await rig.seed(HIGH_CONFIDENCE_DOC)
    gateway.script(
        "/chat/completions", Reply(status, json={"error": {"message": "no", "type": "auth"}})
    )
    caplog.set_level(logging.DEBUG)

    response = await ask(rig)

    assert response.status_code == 502
    assert response.json()["error"]["details"] == {"alias": "smart", "kind": "rejected"}
    assert len(gateway.requests_to("/chat/completions")) == 1
    assert "Gateway rejected the service key" in caplog.text
    assert SERVICE_KEY not in response.text + caplog.text


async def test_u7_a_chat_answer_without_choices_is_a_typed_502_never_a_500(make_rig):
    rig, gateway = await build(make_rig)
    await rig.seed(HIGH_CONFIDENCE_DOC)
    gateway.script(
        "/chat/completions",
        Reply(
            json={"id": "x", "object": "chat.completion", "created": 1, "model": "m", "choices": []}
        ),
    )

    response = await ask(rig)

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "UPSTREAM_MODEL_ERROR"
    assert response.json()["error"]["details"]["kind"] == "unknown"


async def test_u7_a_chat_answer_without_content_is_an_unverified_empty_answer(make_rig):
    # Recorded behavior: the turn completes (200) with an empty answer and verified citations
    # absent; it is the caller's signal that the model said nothing, not a server error.
    rig, gateway = await build(make_rig)
    await rig.seed(HIGH_CONFIDENCE_DOC)
    gateway.script(
        "/chat/completions",
        Reply(
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 1,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": None},
                        "finish_reason": "stop",
                    }
                ],
            }
        ),
    )

    response = await ask(rig)

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "" and body["citations"] == []


# ---- U6: malformed embedding responses ----------------------------------------------------


def embedding_reply(data):
    return Reply(
        json={
            "object": "list",
            "model": "embed",
            "data": data,
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        }
    )


def vector(*values):
    return {"object": "embedding", "index": 0, "embedding": list(values)}


MALFORMED = {
    "data missing": Reply(json={"object": "list", "model": "embed"}),
    "fewer vectors than inputs": embedding_reply([]),
    "empty vector": embedding_reply([vector()]),
    "base64 string": embedding_reply([{"object": "embedding", "index": 0, "embedding": "AAAA"}]),
    "not a json object": Reply(content=b"<html>", headers={"content-type": "text/html"}),
    "a json list": Reply(json=[1, 2]),
    "nan": Reply(
        content=(
            b'{"object":"list","model":"e","data":[{"object":"embedding","index":0,'
            b'"embedding":[NaN,1.0]}],"usage":{"prompt_tokens":1,"total_tokens":1}}'
        ),
        headers={"content-type": "application/json"},
    ),
    "wrong length for EMBEDDING_DIMENSIONS": embedding_reply([vector(1.0, 2.0, 3.0)]),
}


@pytest.mark.parametrize("name", MALFORMED)
async def test_u6_a_malformed_embedding_response_fails_the_job_and_stores_nothing(make_rig, name):
    rig, gateway = await build(make_rig, embedding_dimensions=2)
    gateway.script("/embeddings", MALFORMED[name])

    accepted = await rig.ingest(HIGH_CONFIDENCE_DOC)
    job = (
        await rig.client.get(
            f"/api/v1/rag/ingest/{accepted.json()['job_id']}", headers=auth_header()
        )
    ).json()

    assert job["status"] == "failed", name
    assert job["chunk_count"] is None
    assert await rig.container.vectors.count("tenant-a") == 0  # nothing partial


@pytest.mark.parametrize("name", MALFORMED)
async def test_u6_a_malformed_embedding_response_on_the_query_path_is_a_malformed_502(
    make_rig, name
):
    rig, gateway = await build(make_rig, embedding_dimensions=2)
    gateway.script("/embeddings", MALFORMED[name])

    response = await ask(rig)

    assert response.status_code == 502, name
    assert response.json()["error"]["code"] == "UPSTREAM_MODEL_ERROR"
    assert response.json()["error"]["details"]["kind"] == "malformed"
