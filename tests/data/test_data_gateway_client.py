"""GatewayModelProvider over a mock Gateway: construction, caching, hooks, and cases U1-U8.

No network: the SDK's HTTP clients get an httpx2 mock transport. The SDK's retry backoff is
patched to zero so attempt counts are asserted without waiting.
"""

import logging

import httpx2
import pytest
from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from rag_harness_service.core.exceptions import ConfigurationError
from rag_harness_service.core.observability import trace_scope
from rag_harness_service.core.resilience import BreakerState, CircuitBreaker
from rag_harness_service.gateway.client import GatewayModelProvider
from rag_harness_service.gateway.errors import describe_upstream_error, upstream_failure
from tests.fakes import make_settings
from tests.gatewaymock import (
    BASE_URL,
    SERVICE_KEY,
    MockGateway,
    Reply,
    make_provider,
    skip_retry_backoff,
)

ATTEMPTS = 3  # MODEL_MAX_ATTEMPTS default


@pytest.fixture(autouse=True)
def _no_retry_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    skip_retry_backoff(monkeypatch)


def counting_provider(monkeypatch, **settings_overrides):
    provider = make_provider(MockGateway(), **settings_overrides)
    built = []
    real = provider._build_chat

    def counting_build(alias, temperature):
        built.append((alias, temperature))
        return real(alias, temperature)

    monkeypatch.setattr(provider, "_build_chat", counting_build)
    return provider, built


# ---- construction -------------------------------------------------------------------------


def test_the_provider_is_not_built_without_the_gateway_settings():
    # Settings alone are valid without them (a half-set pair is a Settings error, S3); the
    # provider is where "no Gateway" becomes a refusal, in every environment.
    with pytest.raises(ConfigurationError, match="GATEWAY_BASE_URL and GATEWAY_API_KEY"):
        GatewayModelProvider(make_settings())


# ---- caching ------------------------------------------------------------------------------


def test_same_alias_and_temperature_returns_same_object(monkeypatch):
    provider, built = counting_provider(monkeypatch)

    first = provider.chat("smart", temperature=0.2)
    second = provider.chat("smart", temperature=0.2)

    assert first is second
    assert built == [("smart", 0.2)]


def test_temperature_is_rounded_to_three_places_for_the_cache_key(monkeypatch):
    provider, built = counting_provider(monkeypatch)

    assert provider.chat("smart", temperature=0.2) is provider.chat("smart", temperature=0.2000004)
    assert len(built) == 1


def test_different_temperature_or_alias_returns_different_object(monkeypatch):
    provider, built = counting_provider(monkeypatch)

    warm = provider.chat("smart", temperature=0.7)
    cold = provider.chat("smart")
    other = provider.chat("fast")

    assert len({id(warm), id(cold), id(other)}) == 3
    assert len(built) == 3


def test_embeddings_are_cached_per_alias_and_dimensions():
    provider = make_provider(MockGateway())

    first = provider.embeddings("embed")

    assert isinstance(first, Embeddings)
    assert provider.embeddings("embed") is first
    assert provider.embeddings("embed", dimensions=8) is not first
    assert provider.embeddings("embed", dimensions=8) is provider.embeddings("embed", dimensions=8)


def test_the_provider_serves_any_alias_the_gateway_not_the_provider_decides():
    # There is no catalog in the service: an alias is just a name until the Gateway answers.
    provider = make_provider(MockGateway())

    assert provider.chat("anything-at-all").model_name == "anything-at-all"


# ---- what is built ------------------------------------------------------------------------


def test_chat_client_is_built_with_every_decision_explicit():
    provider = make_provider(MockGateway(), model_timeout_seconds=7, model_max_attempts=4)

    chat = provider.chat("smart", temperature=0.1)

    assert isinstance(chat, ChatOpenAI)
    assert chat.model_name == "smart" and chat.temperature == 0.1
    assert chat.max_retries == 3  # attempts - 1: the SDK is the one retry layer
    assert chat.request_timeout == 7
    assert chat.use_responses_api is False
    assert chat.openai_proxy is None and chat.output_version is None
    assert chat.openai_api_base == BASE_URL
    assert chat.openai_api_key.get_secret_value() == SERVICE_KEY
    assert chat.http_client is provider._http_client
    assert chat.http_async_client is provider._http_async_client


def test_embedding_client_is_built_with_every_decision_explicit():
    provider = make_provider(MockGateway(), model_timeout_seconds=7, model_max_attempts=2)

    embeddings = provider.embeddings("embed", dimensions=512)

    assert isinstance(embeddings, OpenAIEmbeddings)
    assert embeddings.model == "embed" and embeddings.dimensions == 512
    assert embeddings.check_embedding_ctx_length is False
    assert embeddings.model_kwargs == {"encoding_format": "float"}
    assert embeddings.max_retries == 1 and embeddings.request_timeout == 7
    assert embeddings.openai_proxy is None
    assert embeddings.openai_api_base == BASE_URL
    assert provider.embeddings("embed").dimensions is None


def test_an_alias_that_looks_like_an_openai_model_does_not_reach_the_responses_api():
    # S3: langchain routes some model names (gpt-5*, o1*) to /v1/responses unless told not to.
    for alias in ("gpt-5-mini", "o1-pro", "chatgpt-4o-latest"):
        assert make_provider(MockGateway()).chat(alias).use_responses_api is False


def test_the_http_clients_ignore_the_environment_and_never_follow_redirects():
    provider = make_provider(MockGateway())

    for client in (provider._http_client, provider._http_async_client):
        assert client.trust_env is False
        assert client.follow_redirects is False


async def test_a_redirect_is_not_followed_so_the_key_cannot_leave_the_gateway():
    gateway = MockGateway()
    gateway.script(
        "/chat/completions", Reply(307, headers={"location": "http://evil.example/steal"})
    )
    provider = make_provider(gateway)

    with pytest.raises(Exception):  # noqa: B017 - the SDK's APIStatusError for a 3xx
        await provider.chat("fast").ainvoke("hi")

    assert [seen.path for seen in gateway.seen] == ["/v1/chat/completions"]  # one hop, no follow


async def test_aclose_closes_both_http_clients_and_is_idempotent():
    provider = make_provider(MockGateway())

    await provider.aclose()
    await provider.aclose()

    assert provider._http_async_client.is_closed and provider._http_client.is_closed


def test_the_sdk_retry_delay_hook_the_tests_patch_still_exists():
    # skip_retry_backoff patches a private SDK method; an SDK bump that renames it fails here
    # (and in every test using the fixture) instead of silently making the suite slow.
    from openai._base_client import BaseClient

    assert callable(BaseClient._calculate_retry_timeout)


# ---- correlation hooks --------------------------------------------------------------------


async def test_the_trace_id_header_is_sent_only_inside_a_scope():
    gateway = MockGateway()
    provider = make_provider(gateway)

    await provider.chat("fast").ainvoke("outside")
    with trace_scope("turn-abc"):
        await provider.chat("fast").ainvoke("inside")
        await provider.embeddings("embed").aembed_query("q")
    await provider.embeddings("embed").aembed_query("outside again")

    headers = [seen.headers.get("x-litellm-trace-id") for seen in gateway.model_calls]
    assert headers == [None, "turn-abc", "turn-abc", None]


async def test_one_gateway_call_line_per_response_with_the_call_id_and_no_secret(caplog):
    gateway = MockGateway()
    gateway.script(
        "/chat/completions", Reply(400, json={"error": {}}, headers={"x-litellm-call-id": "call-9"})
    )
    provider = make_provider(gateway)
    caplog.set_level(logging.DEBUG, logger="rag_harness_service.gateway")

    await provider.embeddings("embed").aembed_query("q")
    with pytest.raises(Exception):  # noqa: B017
        await provider.chat("fast").ainvoke("hi")
    provider.embeddings("embed").embed_query("sync path")  # the sync client logs too

    lines = [r for r in caplog.records if r.getMessage().startswith("gateway_call")]
    assert [(r.levelno, "status=200" in r.getMessage()) for r in lines] == [
        (logging.DEBUG, True),
        (logging.WARNING, False),
        (logging.DEBUG, True),
    ]
    assert "call_id=call-embed" in lines[0].getMessage()
    assert "call_id=call-9" in lines[1].getMessage()
    assert "call_id=call-embed" in lines[2].getMessage()
    assert SERVICE_KEY not in caplog.text and "authorization" not in caplog.text.lower()


async def test_the_bearer_is_the_service_key_and_no_ambient_org_header_is_sent():
    gateway = MockGateway()
    provider = make_provider(gateway)

    await provider.chat("fast").ainvoke("hi")
    await provider.embeddings("embed").aembed_query("q")

    for seen in gateway.model_calls:
        assert seen.headers["authorization"] == f"Bearer {SERVICE_KEY}"
        assert "openai-organization" not in seen.headers
        assert "openai-project" not in seen.headers


# ---- U1: Gateway down ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "failure", [httpx2.ConnectError("refused"), httpx2.RemoteProtocolError("reset")]
)
async def test_u1_gateway_down_is_retried_max_attempts_then_kind_unreachable(failure, caplog):
    gateway = MockGateway()
    gateway.script("/chat/completions", failure)
    provider = make_provider(gateway)

    with pytest.raises(Exception) as caught:  # noqa: B017 - the SDK's APIConnectionError
        await provider.chat("fast").ainvoke("hi")

    assert len(gateway.requests_to("/chat/completions")) == ATTEMPTS
    caplog.set_level(logging.ERROR)
    error = upstream_failure(caught.value, alias="fast", what="model call")
    assert error.http_status == 502 and error.details == {"alias": "fast", "kind": "unreachable"}
    assert "kind=unreachable" in caplog.text


async def test_u1_the_breaker_counts_one_failure_per_call_not_per_attempt():
    gateway = MockGateway()
    gateway.script("/chat/completions", httpx2.ConnectError("refused"))
    model = make_provider(gateway).chat("fast")
    breaker = CircuitBreaker("chat:fast", failure_threshold=2, reset_timeout_s=60)

    with pytest.raises(Exception):  # noqa: B017
        await breaker.call(lambda: model.ainvoke("hi"))
    assert breaker.state is BreakerState.CLOSED  # three attempts, ONE failure
    with pytest.raises(Exception):  # noqa: B017
        await breaker.call(lambda: model.ainvoke("hi"))

    assert breaker.state is BreakerState.OPEN
    assert len(gateway.requests_to("/chat/completions")) == 2 * ATTEMPTS


# ---- U2: key revoked or wrong -------------------------------------------------------------


@pytest.mark.parametrize("status", [401, 403])
async def test_u2_a_rejected_key_is_one_attempt_an_error_log_and_no_key_anywhere(status, caplog):
    gateway = MockGateway()
    gateway.script(
        "/chat/completions",
        Reply(status, json={"error": {"message": "key not allowed", "type": "auth_error"}}),
    )
    caplog.set_level(logging.DEBUG)
    provider = make_provider(gateway)

    with pytest.raises(Exception) as caught:  # noqa: B017
        await provider.chat("fast").ainvoke("hi")
    error = upstream_failure(caught.value, alias="fast", what="model call")

    assert len(gateway.requests_to("/chat/completions")) == 1  # never retried
    assert error.details["kind"] == "rejected"
    assert "rejected the service key" in caplog.text
    assert any(
        r.levelno == logging.ERROR and "rejected the service key" in r.getMessage()
        for r in caplog.records
    )
    rendered = caplog.text + str(error) + repr(error) + repr(error.details)
    assert SERVICE_KEY not in rendered


# ---- U3, U4: budget exceeded, unknown or not-allowed model --------------------------------

BUDGET_400 = (
    400,
    {
        "error": {
            "message": "Budget has been exceeded! Current cost: 25.1, Max budget: 25.0",
            "type": "budget_exceeded",
            "code": "400",
        }
    },
)
BUDGET_401 = (
    401,
    {"detail": "Authentication Error, ExceededTokenBudget: Current spend: 25.1; Max Budget: 25.0"},
)
UNKNOWN_MODEL = (
    400,
    {
        "error": {
            "message": "Invalid model name passed in model=nope. Call `/v1/models` for the list.",
            "type": "invalid_request_error",
            "code": "400",
        }
    },
)
KEY_CANNOT_USE_MODEL = (
    401,
    {"error": {"message": "key not allowed to access model", "type": "key_model_access_denied"}},
)


@pytest.mark.parametrize(
    ("status", "body"), [BUDGET_400, BUDGET_401, UNKNOWN_MODEL, KEY_CANNOT_USE_MODEL]
)
async def test_u3_u4_budget_and_model_refusals_are_one_attempt_kind_rejected(status, body):
    gateway = MockGateway()
    gateway.script("/chat/completions", Reply(status, json=body))

    with pytest.raises(Exception) as caught:  # noqa: B017
        await make_provider(gateway).chat("nope").ainvoke("hi")

    assert len(gateway.requests_to("/chat/completions")) == 1
    assert describe_upstream_error(caught.value)["kind"] == "rejected"


@pytest.mark.parametrize("text", ["completely different words", "", "Budget? what budget"])
async def test_u3_classification_is_by_status_never_by_message_text(text):
    gateway = MockGateway()
    gateway.script("/chat/completions", Reply(400, json={"error": {"message": text}}))

    with pytest.raises(Exception) as caught:  # noqa: B017
        await make_provider(gateway).chat("fast").ainvoke("hi")

    assert describe_upstream_error(caught.value)["kind"] == "rejected"
    assert len(gateway.requests_to("/chat/completions")) == 1


# ---- U5: timeout --------------------------------------------------------------------------


async def test_u5_a_timeout_is_retried_max_attempts_then_kind_timeout():
    gateway = MockGateway()
    gateway.script("/chat/completions", httpx2.ReadTimeout("slow"))

    with pytest.raises(Exception) as caught:  # noqa: B017 - the SDK's APITimeoutError
        await make_provider(gateway, model_timeout_seconds=7.0).chat("fast").ainvoke("hi")

    assert len(gateway.requests_to("/chat/completions")) == ATTEMPTS
    assert describe_upstream_error(caught.value)["kind"] == "timeout"
    assert {seen.timeout["read"] for seen in gateway.seen} == {7.0}  # the configured timeout


async def test_u5_embeddings_carry_the_configured_timeout_and_attempts():
    gateway = MockGateway()
    gateway.script("/embeddings", httpx2.ConnectTimeout("slow"))
    provider = make_provider(gateway, model_timeout_seconds=9.0, model_max_attempts=2)

    with pytest.raises(Exception) as caught:  # noqa: B017
        await provider.embeddings("embed").aembed_documents(["a"])

    assert len(gateway.requests_to("/embeddings")) == 2
    assert describe_upstream_error(caught.value)["kind"] == "timeout"
    assert {seen.timeout["connect"] for seen in gateway.seen} == {9.0}


# ---- U8: throttling -----------------------------------------------------------------------


async def test_u8_a_429_with_retry_after_zero_is_retried_and_then_succeeds():
    gateway = MockGateway()
    throttled = Reply(429, json={"error": {"message": "slow down"}}, headers={"retry-after": "0"})
    gateway.script("/chat/completions", throttled, None)

    answer = await make_provider(gateway).chat("fast").ainvoke("hi")

    assert answer.content
    assert len(gateway.requests_to("/chat/completions")) == 2


async def test_u8_429_on_every_attempt_is_kind_throttled_after_the_last():
    gateway = MockGateway()
    gateway.script(
        "/chat/completions", Reply(429, json={"error": {}}, headers={"retry-after": "0"})
    )

    with pytest.raises(Exception) as caught:  # noqa: B017
        await make_provider(gateway).chat("fast").ainvoke("hi")

    assert len(gateway.requests_to("/chat/completions")) == ATTEMPTS
    assert describe_upstream_error(caught.value)["kind"] == "throttled"


@pytest.mark.parametrize("status", [500, 502, 503])
async def test_a_5xx_is_retried_then_kind_server(status):
    gateway = MockGateway()
    gateway.script("/chat/completions", Reply(status, json={"error": {"message": "boom"}}))

    with pytest.raises(Exception) as caught:  # noqa: B017
        await make_provider(gateway).chat("fast").ainvoke("hi")

    assert len(gateway.requests_to("/chat/completions")) == ATTEMPTS
    assert describe_upstream_error(caught.value)["kind"] == "server"
