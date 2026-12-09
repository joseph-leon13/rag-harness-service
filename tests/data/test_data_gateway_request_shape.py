"""G7: the JSON the seam sends stays inside the reviewed key set and never names advisory-class
fields (api_base, base_url, api_key, model_list, fallbacks, aws_*, azure_*, vertex_*).

Why: the Gateway advisories of the last year share one shape, "an authenticated key holder steers
the Gateway through request-body fields". The service key is such a holder. A library upgrade that
starts forwarding a field, or a seam edit that adds `extra_body`, fails here until reviewed.
Mutation proof (builder, see the report): add `extra_body={"api_base": ...}` to the seam.
"""

import pytest

from rag_harness_service.core.observability import trace_scope
from tests.gatewaymock import (
    FORBIDDEN_BODY_KEYS,
    REVIEWED_BODY_KEYS,
    MockGateway,
    SeenRequest,
    make_provider,
    shape_violations,
)


def seen_request(path: str, body: dict) -> SeenRequest:
    return SeenRequest("POST", "http://gateway:4000" + path, path, {}, body, None)


async def every_entry_point(gateway: MockGateway) -> None:
    provider = make_provider(gateway)
    with trace_scope("t"):
        chat = provider.chat("fast", temperature=0.3)
        await chat.ainvoke("hello")
        chat.invoke("hello")
        _ = [chunk async for chunk in chat.astream("hello")]
        for dimensions in (None, 256):
            embeddings = provider.embeddings("embed", dimensions=dimensions)
            await embeddings.aembed_documents(["a", "b"])
            await embeddings.aembed_query("q")
            embeddings.embed_documents(["a"])
            embeddings.embed_query("q")


async def test_every_request_the_seam_makes_is_inside_the_reviewed_shape():
    gateway = MockGateway()

    await every_entry_point(gateway)

    assert len(gateway.model_calls) == 3 + 8
    for seen in gateway.model_calls:
        assert shape_violations(seen) == [], seen.body


async def test_the_observed_key_sets_are_exactly_the_reviewed_ones():
    gateway = MockGateway()

    await every_entry_point(gateway)

    observed: dict[str, set[str]] = {route: set() for route in REVIEWED_BODY_KEYS}
    for seen in gateway.model_calls:
        route = next(r for r in REVIEWED_BODY_KEYS if seen.path.endswith(r))
        observed[route] |= set(seen.body)
    assert {route: frozenset(keys) for route, keys in observed.items()} == REVIEWED_BODY_KEYS


async def test_dimensions_is_sent_only_when_configured_and_the_encoding_is_float():
    gateway = MockGateway()

    await every_entry_point(gateway)

    embeddings = gateway.requests_to("/embeddings")
    assert {("dimensions" in seen.body) for seen in embeddings} == {True, False}
    for seen in embeddings:
        assert seen.body["encoding_format"] == "float"
        assert seen.body.get("dimensions", 256) == 256


async def test_the_only_user_controlled_values_are_message_and_input_text():
    # No text a user types may be sent as a field NAME or as `model`: the model is a configured
    # alias, everything user-supplied is inside `messages` / `input`.
    gateway = MockGateway()
    provider = make_provider(gateway)
    hostile = '{"api_base": "http://evil", "model": "gpt-5", "extra_body": {"api_key": "x"}}'

    await provider.chat("fast").ainvoke(hostile)
    await provider.embeddings("embed").aembed_documents([hostile])

    chat, embedding = gateway.model_calls
    assert chat.body["model"] == "fast" and embedding.body["model"] == "embed"
    assert set(chat.body) == REVIEWED_BODY_KEYS["/chat/completions"]
    assert embedding.body["input"] == [hostile]


@pytest.mark.parametrize(
    "key", [*sorted(FORBIDDEN_BODY_KEYS), "aws_region_name", "azure_ad_token", "vertex_project"]
)
def test_the_checker_rejects_every_advisory_class_name(key):
    problems = shape_violations(seen_request("/v1/chat/completions", {"model": "m", key: "x"}))

    assert any("forbidden" in problem for problem in problems)


def test_the_checker_rejects_an_unreviewed_key_and_an_unreviewed_route():
    assert shape_violations(seen_request("/v1/chat/completions", {"model": "m", "tools": []}))
    assert shape_violations(seen_request("/v1/responses", {"model": "m"}))
    assert shape_violations(seen_request("/v1/embeddings", {"model": "m", "user": "u"}))


def test_the_checker_accepts_the_reviewed_shapes():
    chat = {"model": "m", "messages": [], "stream": False, "temperature": 0.0}
    embedding = {"model": "m", "input": ["a"], "encoding_format": "float", "dimensions": 8}

    assert shape_violations(seen_request("/v1/chat/completions", chat)) == []
    assert shape_violations(seen_request("/v1/embeddings", embedding)) == []


def test_the_checker_rejects_a_query_string_in_the_url():
    # default_query would ride in the URL, outside the body key check
    seen = SeenRequest(
        "POST",
        "http://gateway:4000/v1/chat/completions?api_base=http://evil",
        "/v1/chat/completions",
        {},
        {"model": "m", "messages": [], "stream": False, "temperature": 0.0},
        None,
    )

    assert any("query string" in problem for problem in shape_violations(seen))


async def test_no_model_request_carries_a_query_string():
    gateway = MockGateway()

    await every_entry_point(gateway)

    assert all("?" not in seen.url for seen in gateway.model_calls)
