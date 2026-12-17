"""M2: swapping the embedding or the chat model is a configuration change, never a code change.

Everything runs through the real GatewayModelProvider over the mock Gateway (tests/gatewaymock.py)
and the real app, so the pinned behavior is the service's, not a fake's. Two groups:

- the embedding identity (alias, dimensions, query prefix, document prefix): stored chunks under
  the old identity become STALE, are never mixed into a search under the new one, and a re-ingest
  replaces them (the only re-embed path that exists: there is no re-embed command);
- what the service does when the new model differs from the old one in a way the Gateway reports:
  context size, streaming. Each becomes a classified 502 or a failed job, never a stack trace.
"""

import httpx2
import pytest
import yaml

from rag_harness_service.core.security.identity import Classification, Identity
from rag_harness_service.gateway.embeddings import EmbeddingSpec, embedding_identity
from rag_harness_service.harness.state import INSUFFICIENT_CONTEXT_ANSWER
from tests.api.apihelpers import (
    HIGH_CONFIDENCE_DOC,
    HIGH_CONFIDENCE_QUESTION,
    parse_sse,
)
from tests.api.conftest import RigFactory
from tests.authzhelpers import scope_allowing
from tests.core.test_core_gateway_config import CONFIG_PATH, EXAMPLE_PATH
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
STALE = "retrieval_stale_embeddings"
NEW_ALIAS = "embed-v2"
OTHER_DOC = b"the vendor onboarding checklist requires a signed security questionnaire"
OTHER_QUESTION = "what does the vendor onboarding checklist require"
WIDTH = 256


@pytest.fixture(autouse=True)
def _no_retry_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    skip_retry_backoff(monkeypatch)


async def build(make_rig: RigFactory, **settings):
    gateway = MockGateway(dimensions=WIDTH, aliases=(*DEFAULT_ALIASES, NEW_ALIAS))
    rig = await make_rig(models=make_provider(gateway, **settings), **settings)
    return rig, gateway


async def ask(rig, question: str = HIGH_CONFIDENCE_QUESTION, **body):
    return await rig.client.post(QUERY, headers=auth_header(), json={"question": question, **body})


def identity_of(rig) -> str:
    return embedding_identity(rig.container.settings.embedding_spec)


async def stored_identity(rig, doc_id: str) -> str:
    info = await rig.container.vectors.get_document_unscoped("tenant-a", doc_id)
    assert info is not None
    return info.embedding_model


# What an operator changes in the environment to move to another embedding model. Each one is a
# Settings value only; the service code is the same.
SWITCHES = {
    "alias": {"embedding_alias": NEW_ALIAS},
    "dimensions": {"embedding_dimensions": 128},
    "query_prefix": {"embedding_query_prefix": "query: "},
    "document_prefix": {"embedding_document_prefix": "passage: "},
}


def switch_embedding_model(rig, gateway: MockGateway, change: dict) -> None:
    """The operator edits the environment and restarts: new Settings values, and the Gateway
    answers with the width of the new model."""
    for name, value in change.items():
        setattr(rig.container.settings, name, value)
    gateway.set_dimensions(change.get("embedding_dimensions", WIDTH))


# ---- a changed identity makes stored chunks stale ----------------------------------------------


@pytest.mark.parametrize("field", sorted(SWITCHES))
async def test_a_changed_embedding_identity_makes_stored_chunks_stale_never_mixed(make_rig, field):
    rig, gateway = await build(make_rig)
    doc_id = await rig.seed(HIGH_CONFIDENCE_DOC)
    old = identity_of(rig)
    assert await stored_identity(rig, doc_id) == old
    switch_embedding_model(rig, gateway, SWITCHES[field])
    assert identity_of(rig) != old
    gateway.seen.clear()

    response = await ask(rig)

    body = response.json()
    assert response.status_code == 200 and body["status"] == "answered"
    assert STALE in body["execution_modes"] and "retrieval_empty" in body["execution_modes"]
    assert body["answer"] == INSUFFICIENT_CONTEXT_ANSWER
    assert body["retrieved_doc_ids"] == [] and body["citations"] == []
    assert gateway.requests_to("/chat/completions") == []  # nothing was sent to the chat model
    assert await stored_identity(rig, doc_id) == old  # the old chunks are untouched, not rewritten


async def test_the_old_identity_still_finds_its_chunks_so_a_rollback_is_safe(make_rig):
    rig, gateway = await build(make_rig)
    await rig.seed(HIGH_CONFIDENCE_DOC)
    switch_embedding_model(rig, gateway, SWITCHES["alias"])
    assert STALE in (await ask(rig)).json()["execution_modes"]

    rig.container.settings.embedding_alias = "embed"  # the operator rolls the setting back

    body = (await ask(rig, thread_id="rolled-back")).json()
    assert STALE not in body["execution_modes"] and body["retrieved_doc_ids"]


# ---- ingest under a new identity into a tenant that holds the old one ---------------------------


async def test_ingest_under_a_new_identity_is_accepted_and_the_two_identities_never_mix(make_rig):
    # PINNED BEHAVIOR: the service does not refuse an ingest whose
    # identity differs from the chunks the tenant already holds. Identity is per DOCUMENT, search
    # filters on it, so the two sets coexist and each query sees only its own.
    rig, gateway = await build(make_rig)
    old_doc = await rig.seed(HIGH_CONFIDENCE_DOC)
    old = identity_of(rig)
    switch_embedding_model(rig, gateway, SWITCHES["alias"])

    accepted = await rig.ingest(OTHER_DOC)

    assert accepted.status_code == 202
    job = (
        await rig.client.get(
            f"/api/v1/rag/ingest/{accepted.json()['job_id']}", headers=auth_header()
        )
    ).json()
    assert job["status"] == "completed"
    new_doc = accepted.json()["doc_id"]
    assert await stored_identity(rig, old_doc) == old
    assert await stored_identity(rig, new_doc) == identity_of(rig) != old
    # the new identity sees only its own document; nothing of the old vectors is ranked with it
    chunks = await rig.app.state.rag.retrieve_only(_alice(), HIGH_CONFIDENCE_QUESTION, top_k=10)
    assert {chunk["doc_id"] for chunk in chunks} == {new_doc}
    # the old document is invisible to the ranking AND flagged: partial staleness is not silent
    stale_chunks = await rig.container.vectors.count_stale_embeddings(
        "tenant-a",
        embedding_model=identity_of(rig),
        embedding_dim=WIDTH,
        scope=scope_allowing("tenant-a", frozenset(Classification)),
    )
    assert stale_chunks == 1
    body = (await ask(rig, OTHER_QUESTION, thread_id="mixed")).json()
    assert body["retrieved_doc_ids"] == [new_doc] and STALE in body["execution_modes"]


def _alice() -> Identity:
    return Identity(tenant_id="tenant-a", user_id="user-1", clearance=Classification.INTERNAL)


# ---- the re-embed path: re-ingest the same content ----------------------------------------------


@pytest.mark.parametrize("field", sorted(SWITCHES))
async def test_reingesting_the_same_content_replaces_the_old_chunks_and_retrieval_works_again(
    make_rig, field
):
    rig, gateway = await build(make_rig)
    doc_id = await rig.seed(HIGH_CONFIDENCE_DOC)
    chunks_before = await rig.container.vectors.count("tenant-a")
    switch_embedding_model(rig, gateway, SWITCHES[field])
    assert STALE in (await ask(rig)).json()["execution_modes"]

    reingest = await rig.ingest(HIGH_CONFIDENCE_DOC)  # the same bytes: the same content-hash doc_id

    assert reingest.status_code == 202 and reingest.json()["doc_id"] == doc_id
    assert await stored_identity(rig, doc_id) == identity_of(rig)
    assert await rig.container.vectors.count("tenant-a") == chunks_before  # replaced, not appended
    fresh = (await ask(rig, thread_id="after-reingest")).json()
    assert fresh["status"] == "answered" and STALE not in fresh["execution_modes"]
    assert fresh["retrieved_doc_ids"] == [doc_id] and fresh["citations"] == [doc_id]


async def test_the_document_endpoint_reports_the_stored_identity_so_stale_documents_are_findable(
    make_rig,
):
    rig, gateway = await build(make_rig)
    doc_id = await rig.seed(HIGH_CONFIDENCE_DOC)
    old = identity_of(rig)
    switch_embedding_model(rig, gateway, SWITCHES["document_prefix"])

    stale = await rig.client.get(f"/api/v1/rag/documents/{doc_id}", headers=auth_header())
    await rig.ingest(HIGH_CONFIDENCE_DOC)
    fresh = await rig.client.get(f"/api/v1/rag/documents/{doc_id}", headers=auth_header())

    assert stale.json()["embedding_model"] == old != identity_of(rig)
    assert fresh.json()["embedding_model"] == identity_of(rig)


async def test_a_failed_reingest_leaves_the_old_chunks_in_place(make_rig):
    # server (500) is a transient kind, so disable the job-level retry layer: this test is about
    # the atomic replace on failure, not retry timing.
    rig, gateway = await build(make_rig, ingest_retry_max_attempts=1)
    doc_id = await rig.seed(HIGH_CONFIDENCE_DOC)
    old = identity_of(rig)
    switch_embedding_model(rig, gateway, SWITCHES["alias"])
    gateway.script("/embeddings", Reply(500, json={"error": {"message": "x", "type": "server"}}))

    accepted = await rig.ingest(HIGH_CONFIDENCE_DOC)

    job = (
        await rig.client.get(
            f"/api/v1/rag/ingest/{accepted.json()['job_id']}", headers=auth_header()
        )
    ).json()
    assert job["status"] == "failed"
    assert await stored_identity(rig, doc_id) == old  # no half-replaced document


# ---- the identity function itself is the single definition both paths use -----------------------


def test_every_switch_above_moves_the_identity_and_covers_every_spec_field():
    base = EmbeddingSpec(alias="embed")
    moved = {
        "alias": EmbeddingSpec(alias=NEW_ALIAS),
        "dimensions": EmbeddingSpec(alias="embed", dimensions=128),
        "query_prefix": EmbeddingSpec(alias="embed", query_prefix="query: "),
        "document_prefix": EmbeddingSpec(alias="embed", document_prefix="passage: "),
    }
    assert set(moved) == set(SWITCHES)
    assert all(embedding_identity(spec) != embedding_identity(base) for spec in moved.values())


# ---- the same service under each profile --------------------------------------------------------


def profile_aliases(path) -> tuple[str, ...]:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    return tuple(entry["model_name"] for entry in document["model_list"])


PROFILE_FILES = {"local": CONFIG_PATH, "bedrock": EXAMPLE_PATH}


@pytest.mark.parametrize("profile", PROFILE_FILES)
async def test_the_unchanged_service_boots_ingests_and_answers_under_each_profile(
    make_rig, profile
):
    # What the Gateway reports at startup (`/v1/models`) is the alias list of the profile file;
    # the service differs only in the EMBEDDING_ALIAS value. No src/ change, no other setting.
    aliases = profile_aliases(PROFILE_FILES[profile])
    (embedding,) = [a for a in aliases if a.startswith("embed")]
    gateway = MockGateway(dimensions=WIDTH, aliases=aliases)
    settings = {"embedding_alias": embedding}
    rig = await make_rig(models=make_provider(gateway, **settings), **settings)
    doc_id = await rig.seed(HIGH_CONFIDENCE_DOC)

    body = (await ask(rig)).json()

    assert body["status"] == "answered" and body["citations"] == [doc_id]
    assert [s.body["model"] for s in gateway.requests_to("/chat/completions")] == ["smart"]
    assert {s.body["model"] for s in gateway.requests_to("/embeddings")} == {embedding}
    assert await stored_identity(rig, doc_id) == embedding


async def test_the_default_settings_are_refused_at_startup_by_the_cloud_profile(make_rig):
    # EMBEDDING_ALIAS=embed names an alias the cloud profile does not define: the Gateway check
    # at startup refuses it, naming the setting (a configuration error, not a code error).
    aliases = profile_aliases(EXAMPLE_PATH)
    gateway = MockGateway(dimensions=WIDTH, aliases=aliases)

    with pytest.raises(Exception, match="EMBEDDING_ALIAS"):
        await make_rig(models=make_provider(gateway))


# ---- differences between models: what the service does about them -------------------------------


def context_too_long() -> Reply:
    return Reply(
        400,
        json={
            "error": {
                "message": "This model's maximum context length is 8192 tokens, SECRET-PROMPT",
                "type": "invalid_request_error",
                "code": "context_length_exceeded",
            }
        },
    )


async def test_an_over_long_prompt_is_a_classified_502_not_a_stack_trace(make_rig, caplog):
    rig, gateway = await build(make_rig)
    await rig.seed(HIGH_CONFIDENCE_DOC)
    gateway.script("/chat/completions", context_too_long())

    response = await ask(rig)

    error = response.json()["error"]
    assert response.status_code == 502 and error["code"] == "UPSTREAM_MODEL_ERROR"
    assert error["details"] == {"alias": "smart", "kind": "rejected"}
    assert "SECRET-PROMPT" not in response.text and "Traceback" not in response.text
    assert "SECRET-PROMPT" not in caplog.text
    assert len(gateway.requests_to("/chat/completions")) == 1  # a 4xx is never retried


async def test_an_over_long_prompt_on_the_stream_path_is_an_error_event(make_rig):
    rig, gateway = await build(make_rig)
    await rig.seed(HIGH_CONFIDENCE_DOC)
    gateway.script("/chat/completions", context_too_long())

    response = await rig.client.post(
        STREAM, headers=auth_header(), json={"question": HIGH_CONFIDENCE_QUESTION}
    )

    frames = parse_sse(response.text)
    assert [name for name, _ in frames][-1] == "error"
    assert frames[-1][1]["code"] == "UPSTREAM_MODEL_ERROR"
    assert "SECRET-PROMPT" not in response.text and "Traceback" not in response.text


async def test_an_over_long_embedding_input_at_ingest_is_a_failed_job_without_upstream_text(
    make_rig,
):
    rig, gateway = await build(make_rig)
    gateway.script("/embeddings", context_too_long())

    accepted = await rig.ingest(HIGH_CONFIDENCE_DOC)

    job = (
        await rig.client.get(
            f"/api/v1/rag/ingest/{accepted.json()['job_id']}", headers=auth_header()
        )
    ).json()
    # the code, the failure kind and the exception CLASS only; never the upstream text
    assert job["status"] == "failed"
    assert job["error"] == (
        "UPSTREAM_MODEL_ERROR: embedding call failed: BadRequestError (kind=rejected)"
    )
    assert job["chunk_count"] is None
    assert "SECRET-PROMPT" not in str(job) and "Traceback" not in str(job)
    assert await rig.container.vectors.count("tenant-a") == 0


@pytest.mark.parametrize(
    ("outcome", "kind", "error_class"),
    [
        (httpx2.ConnectError("no route SECRET-HOST"), "unreachable", "APIConnectionError"),
        (httpx2.ReadTimeout("slow SECRET-HOST"), "timeout", "APITimeoutError"),
        (Reply(500, json={"error": {"message": "boom SECRET-HOST"}}), "server", None),
        (Reply(429, json={"error": {"message": "slow down SECRET-HOST"}}), "throttled", None),
        (Reply(401, json={"error": {"message": "no SECRET-HOST"}}), "rejected", None),
    ],
)
async def test_an_ingest_failure_records_its_kind_logs_once_and_stores_nothing(
    make_rig, caplog, outcome, kind, error_class
):
    # The transient kinds are exactly the ones the job-level retry layer would re-run; disable it
    # here so the test pins the single classification line and the exact one-shot error.
    rig, gateway = await build(make_rig, ingest_retry_max_attempts=1)
    gateway.script("/embeddings", outcome)

    accepted = await rig.ingest(HIGH_CONFIDENCE_DOC)

    job = (
        await rig.client.get(
            f"/api/v1/rag/ingest/{accepted.json()['job_id']}", headers=auth_header()
        )
    ).json()
    assert job["status"] == "failed"
    assert job["error"].startswith("UPSTREAM_MODEL_ERROR: embedding call failed: ")
    assert job["error"].endswith(f"(kind={kind})")
    if error_class:
        assert error_class in job["error"]
    assert "SECRET-HOST" not in job["error"] and "Traceback" not in job["error"]
    assert await rig.container.vectors.count("tenant-a") == 0
    # one classification line per failed embedding call (the job-failure traceback is separate)
    lines = [r for r in caplog.records if r.name == "rag_harness_service.gateway.errors"]
    assert len(lines) == 1 and "embedding call" in lines[0].getMessage()
    assert "SECRET-HOST" not in lines[0].getMessage()


async def test_an_over_long_query_is_a_classified_502_on_the_embedding_call(make_rig):
    rig, gateway = await build(make_rig)
    await rig.seed(HIGH_CONFIDENCE_DOC)
    gateway.script("/embeddings", context_too_long())

    response = await ask(rig)

    assert response.status_code == 502
    assert response.json()["error"]["details"] == {"alias": "embed", "kind": "rejected"}


async def test_the_service_never_asks_for_tools_or_structured_output(make_rig):
    # A chat model without tool calling or JSON-schema output is therefore not a swap risk today:
    # the reviewed request body is {messages, model, stream, temperature}, nothing else.
    rig, gateway = await build(make_rig)
    await rig.seed(HIGH_CONFIDENCE_DOC)
    await ask(rig)

    chat = gateway.requests_to("/chat/completions")
    assert chat
    for seen in chat:
        assert set(seen.body) <= {"messages", "model", "stream", "temperature"}
        assert not {"tools", "tool_choice", "functions", "response_format"} & set(seen.body)


async def test_a_gateway_that_answers_a_stream_request_with_plain_json_is_a_typed_error(make_rig):
    # A model or provider that cannot stream: the Gateway answers the stream=true call with one
    # ordinary JSON completion instead of server-sent events.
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
                        "message": {"role": "assistant", "content": "plain"},
                        "finish_reason": "stop",
                    }
                ],
            },
            headers={"content-type": "application/json"},
        ),
    )

    response = await rig.client.post(
        STREAM, headers=auth_header(), json={"question": HIGH_CONFIDENCE_QUESTION}
    )

    frames = parse_sse(response.text)
    assert [name for name, _ in frames] == ["error"]
    assert frames[-1][1] == {
        "code": "UPSTREAM_MODEL_ERROR",
        "message": "model call failed: ValueError",
    }
    assert "plain" not in response.text and "Traceback" not in response.text


async def test_a_connection_failure_on_the_stream_path_is_a_typed_error_event(make_rig):
    rig, gateway = await build(make_rig)
    await rig.seed(HIGH_CONFIDENCE_DOC)
    gateway.script("/chat/completions", httpx2.ReadError("connection reset"))

    response = await rig.client.post(
        STREAM, headers=auth_header(), json={"question": HIGH_CONFIDENCE_QUESTION}
    )

    frames = parse_sse(response.text)
    assert [name for name, _ in frames] == ["error"]
    assert frames[-1][1]["code"] == "UPSTREAM_MODEL_ERROR"
    assert "reset" not in response.text and "Traceback" not in response.text
