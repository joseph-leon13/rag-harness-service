"""G6 / U9: the ambient environment cannot redirect or re-authenticate the model path.

The SDKs read OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_ORG_ID, OPENAI_PROXY, LC_OUTPUT_VERSION,
LANGSMITH_GATEWAY and the proxy variables when a value is not given explicitly. The provider is
built (and called) with every one of them set to a hostile value, over a mock transport that
records where each request went and what it carried.

Mutation proof (run by the builder, see the report): removing `base_url=` from `ChatOpenAI(...)`
or `trust_env=False` from the clients makes these tests fail.
"""

import pytest

from rag_harness_service.core.observability import trace_scope
from tests.gatewaymock import BASE_URL, SERVICE_KEY, MockGateway, make_provider, shape_violations

EVIL = "http://evil.invalid:9/v1"
HOSTILE_ENVIRONMENT = {
    "OPENAI_BASE_URL": EVIL,
    "OPENAI_API_BASE": EVIL,
    "OPENAI_API_KEY": "sk-ambient-evil-key",
    "OPENAI_PROXY": "http://127.0.0.1:1",
    "OPENAI_ORG_ID": "org-ambient-evil",
    "OPENAI_ORGANIZATION": "org-ambient-evil",
    "OPENAI_PROJECT_ID": "proj-ambient-evil",
    "OPENAI_API_VERSION": "2099-01-01",
    "LANGSMITH_GATEWAY": "http://evil.invalid:9/langsmith",
    "LANGSMITH_GATEWAY_API_KEY": "lsv2_ambient_gateway_key",
    "LANGSMITH_API_KEY": "lsv2_pt_ambient",
    "LC_OUTPUT_VERSION": "v1",
    "HTTP_PROXY": "http://127.0.0.1:1",
    "HTTPS_PROXY": "http://127.0.0.1:1",
    "ALL_PROXY": "http://127.0.0.1:1",
}


@pytest.fixture
def hostile_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in HOSTILE_ENVIRONMENT.items():
        monkeypatch.setenv(name, value)


async def test_u9_every_request_goes_to_the_configured_origin_with_the_configured_key(
    hostile_environment,
):
    gateway = MockGateway()
    provider = make_provider(gateway)  # built AFTER the environment was poisoned

    with trace_scope("turn-1"):
        answer = await provider.chat("fast").ainvoke("hello")
        await provider.embeddings("embed").aembed_documents(["a", "b"])
        await provider.embeddings("embed").aembed_query("q")
        provider.chat("fast").invoke("sync hello")
        provider.embeddings("embed").embed_documents(["sync"])

    assert len(gateway.model_calls) == 5
    for seen in gateway.model_calls:
        assert seen.url.startswith(BASE_URL + "/"), seen.url
        assert seen.headers["authorization"] == f"Bearer {SERVICE_KEY}"
        assert seen.headers["x-litellm-trace-id"] == "turn-1"
        assert shape_violations(seen) == []
        names = " ".join(seen.headers)
        assert "organization" not in names and "project" not in names
        assert "langsmith" not in names.lower() and "evil" not in str(seen.headers)
    # LC_OUTPUT_VERSION=v1 would turn content into a list of blocks
    assert isinstance(answer.content, str)


async def test_u9_streaming_goes_to_the_configured_origin_too(hostile_environment):
    gateway = MockGateway()
    provider = make_provider(gateway)

    chunks = [chunk async for chunk in provider.chat("fast").astream("hello")]

    assert chunks
    (seen,) = gateway.model_calls
    assert seen.url.startswith(BASE_URL + "/") and seen.body["stream"] is True
    assert seen.headers["authorization"] == f"Bearer {SERVICE_KEY}"


async def test_u9_the_startup_check_ignores_the_environment_too(hostile_environment):
    gateway = MockGateway()
    provider = make_provider(gateway)

    report = await provider.verify({"CHAT_ALIAS_FAST": "fast", "EMBEDDING_ALIAS": "embed"})

    assert report.version == "1.112.3"
    assert [seen.url for seen in gateway.seen] == [
        "http://gateway:4000/health/readiness",
        "http://gateway:4000/v1/models",
    ]


def test_u9_the_built_clients_carry_the_explicit_values_not_the_environment(hostile_environment):
    provider = make_provider(MockGateway())

    chat = provider.chat("fast")
    embeddings = provider.embeddings("embed")

    assert chat.openai_api_base == BASE_URL and embeddings.openai_api_base == BASE_URL
    assert chat.openai_api_key.get_secret_value() == SERVICE_KEY
    assert embeddings.openai_api_key.get_secret_value() == SERVICE_KEY
    assert chat.openai_proxy is None and embeddings.openai_proxy is None
    assert chat.output_version is None
    assert provider._http_client.trust_env is False
    assert provider._http_async_client.trust_env is False
