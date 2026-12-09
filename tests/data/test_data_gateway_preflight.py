"""verify_gateway: cases V1-V9 against a mock transport; no network."""

import logging

import httpx
import pytest

from rag_harness_service.core.exceptions import ConfigurationError, ServiceUnavailableError
from rag_harness_service.gateway import preflight
from rag_harness_service.gateway.preflight import GatewayReport, verify_gateway

BASE = "http://gateway:4000/v1"
KEY = "sk-secret-service-key-123"
HEALTHY = {"status": "healthy", "db": "connected", "litellm_version": "1.112.2"}
MODELS = {"data": [{"id": "fast"}, {"id": "smart"}, {"id": "embed-titan-v2"}]}


class Gateway:
    """Mock transport recording requests; each route answers a response or raises."""

    def __init__(self, readiness=None, models=None):
        self.requests: list[httpx.Request] = []
        self.readiness = readiness or httpx.Response(200, json=HEALTHY)
        self.models = models or httpx.Response(200, json=MODELS)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        route = self.readiness if request.url.path.endswith("/health/readiness") else self.models
        if isinstance(route, Exception):
            raise route
        return route

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)


def ready(body=HEALTHY, version="1.112.2", status=200):
    """A readiness response. The version lives in the BODY (`litellm_version`), never in a header:
    the Gateway sets x-litellm-version on model-API responses only. `version=None` omits it."""
    if isinstance(body, dict) and version is not None:
        body = {**body, "litellm_version": version}
    return httpx.Response(status, json=body)


async def run(gateway, required=("fast", "embed-titan-v2")):
    return await verify_gateway(BASE, KEY, required, transport=gateway.transport)


async def test_v1_all_good_reports_version_and_aliases_with_two_requests():
    gateway = Gateway()

    report = await run(gateway)

    assert report == GatewayReport(version="1.112.2", aliases=("embed-titan-v2", "fast", "smart"))
    paths = [r.url.path for r in gateway.requests]
    assert paths == ["/health/readiness", "/v1/models"]
    assert "authorization" not in gateway.requests[0].headers
    assert gateway.requests[1].headers["authorization"] == f"Bearer {KEY}"


async def test_v2_database_not_connected_is_refused():
    gateway = Gateway(readiness=ready({"status": "healthy", "db": "disconnected"}))

    with pytest.raises(ConfigurationError, match="database is not connected"):
        await run(gateway)


async def test_unhealthy_status_is_refused():
    with pytest.raises(ConfigurationError, match="not healthy"):
        await run(Gateway(readiness=ready({"status": "unhealthy", "db": "connected"})))


async def test_v2_readiness_503_is_unavailable_and_names_the_database():
    gateway = Gateway(readiness=ready({"status": "unhealthy"}, status=503))

    with pytest.raises(ServiceUnavailableError, match="database is not connected"):
        await run(gateway)
    assert len(gateway.requests) == 1


async def test_v3_no_database_is_refused_with_the_virtual_key_reason():
    gateway = Gateway(readiness=ready({"status": "healthy", "db": "Not connected"}))

    with pytest.raises(ConfigurationError, match="no database; virtual keys need one"):
        await run(gateway)
    assert len(gateway.requests) == 1  # the key is never sent


@pytest.mark.parametrize("version", [None, "", "  ", "x y", "1.0\nInjected", "v", "a" * 65])
async def test_v4_missing_or_unusable_body_version_is_not_a_litellm_gateway(version):
    body = {"status": "healthy", "db": "connected"}
    if version is not None:
        body["litellm_version"] = version
    gateway = Gateway(readiness=httpx.Response(200, json=body))

    with pytest.raises(ConfigurationError, match="not a LiteLLM Gateway"):
        await run(gateway)
    assert len(gateway.requests) == 1  # the key is never sent


async def test_v4_the_version_header_alone_does_not_identify_the_gateway():
    # The Gateway sets x-litellm-version on model-API responses, not on readiness: a server that
    # only copies the header must not pass, and a real Gateway is not required to send it.
    only_header = httpx.Response(
        200,
        json={"status": "healthy", "db": "connected"},
        headers={"x-litellm-version": "1.112.2"},
    )
    with pytest.raises(ConfigurationError, match="not a LiteLLM Gateway"):
        await run(Gateway(readiness=only_header))


@pytest.mark.parametrize(("raw", "expected"), [("1.112.3", "1.112.3"), ("v1.112.3", "1.112.3")])
async def test_v1_the_version_is_read_from_the_body_without_a_leading_v(raw, expected):
    report = await run(Gateway(readiness=ready(version=raw)))

    assert report.version == expected


@pytest.mark.parametrize("database", ["stalled", "Stalled", "disconnected"])
async def test_v2_stalled_database_is_refused_like_disconnected(database):
    gateway = Gateway(readiness=ready({"status": "healthy", "db": database}))

    # the message names the state the Gateway reported
    with pytest.raises(
        ConfigurationError, match=rf"database is not connected \(it reports {database}\)"
    ):
        await run(gateway)
    assert len(gateway.requests) == 1


@pytest.mark.parametrize("status", [401, 403])
async def test_v5_models_rejection_is_a_key_refusal(status):
    gateway = Gateway(models=httpx.Response(status, json={"error": {"message": "nope"}}))

    with pytest.raises(ConfigurationError, match="rejected the service key"):
        await run(gateway)


async def test_v6_missing_alias_names_setting_alias_and_offered_ids():
    required = {"CHAT_ALIAS_FAST": "fast", "EMBEDDING_ALIAS": "embed-gone"}

    with pytest.raises(ConfigurationError) as caught:
        await verify_gateway(BASE, KEY, required, transport=Gateway().transport)

    text = str(caught.value)
    assert "EMBEDDING_ALIAS='embed-gone'" in text
    assert "CHAT_ALIAS_FAST" not in text
    assert "embed-titan-v2, fast, smart" in text


async def test_v6_plain_collection_lists_the_missing_alias():
    with pytest.raises(ConfigurationError, match="embed-gone"):
        await run(Gateway(), required=["fast", "embed-gone"])


@pytest.mark.parametrize(
    "failure",
    [
        httpx.ConnectError("refused"),
        httpx.ReadTimeout("slow"),
        httpx.ConnectTimeout("slow"),
        httpx.RemoteProtocolError("reset"),
    ],
)
async def test_v7_transport_failures_are_unavailable_without_retry(failure):
    gateway = Gateway(readiness=failure)

    with pytest.raises(ServiceUnavailableError):
        await run(gateway)
    assert len(gateway.requests) == 1


async def test_v7_models_5xx_is_unavailable_without_retry():
    gateway = Gateway(models=httpx.Response(502))

    with pytest.raises(ServiceUnavailableError, match="HTTP 502"):
        await run(gateway)
    assert len(gateway.requests) == 2


@pytest.mark.parametrize(
    "scenario",
    [
        {"models": httpx.Response(401)},
        {"models": httpx.Response(200, json={"data": [{"id": "x"}]})},
        {"models": httpx.ConnectError("boom")},
        {"models": httpx.Response(503)},
        {"models": httpx.Response(200, content=b"<html>")},
        {"readiness": httpx.ReadTimeout("slow")},
    ],
)
async def test_v8_key_and_url_never_in_exception_text_or_log(scenario, caplog):
    caplog.set_level(logging.DEBUG)
    with pytest.raises((ConfigurationError, ServiceUnavailableError)) as caught:
        await run(Gateway(**scenario), required=("fast", "missing"))

    # httpx's own INFO line carries the URL (never the key); our exceptions carry neither.
    assert KEY not in repr(caught.value) + str(caught.value) + caplog.text
    assert "gateway:4000" not in repr(caught.value) + str(caught.value)
    assert caught.value.__cause__ is None  # nothing chained that could carry the request


@pytest.mark.parametrize("which", ["readiness", "models"])
@pytest.mark.parametrize(
    "failure",
    [
        httpx.ConnectError(f"cannot reach {BASE} using {KEY}"),
        httpx.ReadTimeout(f"timed out calling {BASE} with {KEY}"),
    ],
)
async def test_v8_transport_errors_carrying_key_and_host_are_not_echoed(which, failure, caplog):
    caplog.set_level(logging.DEBUG)
    with pytest.raises(ServiceUnavailableError) as caught:
        await run(Gateway(**{which: failure}))

    rendered = repr(caught.value) + str(caught.value)
    assert KEY not in rendered + caplog.text
    assert "gateway" not in rendered and "4000" not in rendered
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__  # `from None`: the traceback cannot show the cause


@pytest.mark.parametrize("status", [500, 502, 503])
async def test_v7_readiness_5xx_is_unavailable_including_plain_500(status):
    gateway = Gateway(readiness=httpx.Response(status))

    with pytest.raises(ServiceUnavailableError, match=f"HTTP {status}"):
        await run(gateway)
    assert len(gateway.requests) == 1


@pytest.mark.parametrize(
    "key", ["", " ", "sk-a\nb", "sk-a\rb", "sk-a\x00b", "sk-\u00e9", " sk-lead", "sk-trail\t"]
)
async def test_unusable_api_key_is_refused_before_any_request_and_not_echoed(key):
    gateway = Gateway()

    with pytest.raises(ConfigurationError) as caught:
        await verify_gateway(BASE, key, ["fast"], transport=gateway.transport)

    assert gateway.requests == []
    assert key.strip() == "" or key not in str(caught.value) + repr(caught.value)


@pytest.mark.parametrize("body", [{"status": "healthy"}, {"status": "healthy", "db": None}])
async def test_v9_absent_or_null_db_is_not_connected(body):
    with pytest.raises(ConfigurationError, match="database is not connected"):
        await run(Gateway(readiness=ready(body)))


@pytest.mark.parametrize("body", [[], "x", {"status": "healthy", "db": "Connected"}])
async def test_readiness_body_must_say_healthy_and_exactly_connected(body):
    with pytest.raises(ConfigurationError):
        await run(Gateway(readiness=ready(body)))


async def test_non_json_readiness_and_wrong_status_are_refusals():
    html = httpx.Response(200, content=b"<html>")
    with pytest.raises(ConfigurationError, match="not JSON"):
        await run(Gateway(readiness=html))
    with pytest.raises(ConfigurationError, match="HTTP 404"):
        await run(Gateway(readiness=httpx.Response(404)))


@pytest.mark.parametrize("body", [{"data": "x"}, ["a"], {}])
async def test_models_without_a_data_list_is_refused(body):
    with pytest.raises(ConfigurationError, match="no data list"):
        await run(Gateway(models=httpx.Response(200, json=body)))


@pytest.mark.parametrize(
    ("base", "root"),
    [
        ("http://g:4000/v1", "http://g:4000"),
        ("http://g:4000/v1/", "http://g:4000"),
        ("http://g:4000", "http://g:4000"),
        ("https://h/prefix/v1", "https://h/prefix"),
    ],
)
async def test_health_root_is_the_base_minus_one_trailing_v1(base, root):
    gateway = Gateway()

    await verify_gateway(base, KEY, ["fast"], transport=gateway.transport)

    assert str(gateway.requests[0].url) == f"{root}/health/readiness"


async def test_client_ignores_the_environment_and_does_not_follow_redirects(monkeypatch):
    seen: dict = {}
    real = httpx.AsyncClient

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(preflight.httpx, "AsyncClient", spy)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:1")

    await run(Gateway())

    assert seen["trust_env"] is False
    assert seen["follow_redirects"] is False
    assert seen["timeout"].connect == 3.0 and seen["timeout"].read == 10.0


async def test_redirect_is_not_followed_so_the_key_cannot_leave():
    gateway = Gateway(models=httpx.Response(302, headers={"location": "http://evil/"}))

    with pytest.raises(ConfigurationError, match="HTTP 302"):
        await run(gateway)
    assert all(r.url.host == "gateway" for r in gateway.requests)
