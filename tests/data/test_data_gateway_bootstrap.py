"""gateway-bootstrap over a mock transport: cases B1 to B7 of GATEWAY-PLAN section 7, plus the
policy, key-value and URL refusals that protect the master key. No network, no Gateway."""

import copy
import hashlib
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from rag_harness_service.gateway import bootstrap
from rag_harness_service.gateway.bootstrap import (
    BootstrapError,
    KeyPolicy,
    check_gateway_url,
    differences,
    key_digest,
    load_policy,
    main,
    run_bootstrap,
)

ROOT = Path(__file__).resolve().parents[2]
REAL_POLICY = ROOT / "docker" / "litellm" / "keys.yaml"
MASTER = "sk-master-" + "M" * 30
SERVICE_KEY = "sk-service-" + "S" * 30
EVAL_KEY = "sk-eval-" + "E" * 30
SECRET_VALUES = {
    "gateway_master_key": MASTER,
    "gateway_api_key": SERVICE_KEY,
    "gateway_eval_api_key": EVAL_KEY,
}
READY = {"status": "healthy", "db": "connected", "litellm_version": "1.112.3"}


class FakeGateway:
    """A tiny stateful stand-in for the three key endpoints and readiness."""

    def __init__(self, *, master: str = MASTER) -> None:
        self.master = master
        self.keys: dict[str, dict[str, Any]] = {}  # sha256 -> the Gateway's view of the key
        self.requests: list[httpx.Request] = []
        self.readiness: tuple[int, Any] = (200, dict(READY))
        self.generate_status = 200
        self.update_status = 200
        self.lookup_status: int | None = None  # forces every /key/info answer
        self.store: Callable[[dict[str, Any]], dict[str, Any]] = lambda info: info

    def seed(self, value: str, **fields: Any) -> None:
        self.keys[key_digest(value)] = {"status": "active", **fields}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == "/health/readiness":
            status, body = self.readiness
            return httpx.Response(status, json=body)
        if request.headers.get("authorization") != f"Bearer {self.master}":
            return httpx.Response(401, json={"error": {"message": "bad key"}})
        if path == "/key/info":
            if self.lookup_status is not None:
                return httpx.Response(self.lookup_status, json={"error": "x"})
            info = self.keys.get(request.url.params["key"])
            if info is None:
                return httpx.Response(404, json={"error": {"message": "Key not found"}})
            return httpx.Response(200, json={"key": request.url.params["key"], "info": info})
        body = json.loads(request.content)
        digest = key_digest(body["key"])
        if path == "/key/generate":
            if self.generate_status != 200:
                return httpx.Response(self.generate_status, json={"error": "rejected"})
            self.keys[digest] = self.store(
                {"status": "active"} | {k: v for k, v in body.items() if k != "key"}
            )
            return httpx.Response(200, json={"key": body["key"]})
        if path == "/key/update":
            if self.update_status != 200:
                return httpx.Response(self.update_status, json={"error": "rejected"})
            self.keys[digest] = self.store(
                self.keys[digest] | {k: v for k, v in body.items() if k != "key"}
            )
            return httpx.Response(200, json={"key": body["key"]})
        return httpx.Response(404)

    def calls(self, path: str) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path == path]


@pytest.fixture
def gateway() -> FakeGateway:
    return FakeGateway()


@pytest.fixture
def secrets_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "secrets"
    directory.mkdir()
    for name, value in SECRET_VALUES.items():
        (directory / name).write_text(value, encoding="utf-8")
    return directory


@pytest.fixture
def environ(monkeypatch: pytest.MonkeyPatch, secrets_dir: Path) -> None:
    monkeypatch.setenv("GATEWAY_POLICY_PATH", str(REAL_POLICY))
    monkeypatch.setenv("RAG_SECRETS_DIR", str(secrets_dir))
    monkeypatch.setenv("GATEWAY_BOOTSTRAP_URL", "http://gateway:4000")


def run_main(gateway: FakeGateway) -> int:
    return main(transport=httpx.MockTransport(gateway))


def policy_keys() -> tuple[KeyPolicy, KeyPolicy]:
    keys = load_policy(REAL_POLICY)
    return keys[0], keys[1]


def assert_no_secret_anywhere(*texts: str) -> None:
    blob = "\n".join(texts)
    for value in SECRET_VALUES.values():
        assert value not in blob


def test_b1_absent_keys_are_created_with_the_policy_and_the_run_exits_zero(
    gateway: FakeGateway, environ: None, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_main(gateway) == 0
    service, evaluation = policy_keys()
    assert len(gateway.keys) == 2
    created = {
        json.loads(r.content)["key"]: json.loads(r.content) for r in gateway.calls("/key/generate")
    }
    assert set(created) == {SERVICE_KEY, EVAL_KEY}
    body = created[SERVICE_KEY]
    assert body["key_alias"] == "rag-service" and body["models"] == ["fast", "smart", "embed"]
    assert body["allowed_routes"] == ["/v1/chat/completions", "/v1/embeddings", "/v1/models"]
    assert body["max_budget"] == 25.0 and body["budget_duration"] == "30d"
    assert created[EVAL_KEY]["key_alias"] == "rag-eval" and created[EVAL_KEY]["max_budget"] == 100.0
    assert not gateway.calls("/key/update")
    out = capsys.readouterr()
    assert "created ['rag-service', 'rag-eval']" in out.out and out.err == ""
    assert service.name == "rag-service" and evaluation.name == "rag-eval"


def test_b2_a_wider_existing_key_is_updated_to_the_policy_and_the_second_run_changes_nothing(
    gateway: FakeGateway, environ: None, capsys: pytest.CaptureFixture[str]
) -> None:
    gateway.seed(
        SERVICE_KEY,
        key_alias="rag-service",
        models=["fast", "smart", "embed", "judge", "other"],
        allowed_routes=["/v1/chat/completions", "/key/generate"],
        max_budget=9999.0,
        budget_duration="365d",
    )
    assert run_main(gateway) == 0
    assert len(gateway.calls("/key/update")) == 1
    assert len(gateway.calls("/key/generate")) == 1  # only the eval key was absent
    info = gateway.keys[key_digest(SERVICE_KEY)]
    assert info["models"] == ["fast", "smart", "embed"] and info["max_budget"] == 25.0
    assert info["allowed_routes"] == ["/v1/chat/completions", "/v1/embeddings", "/v1/models"]
    capsys.readouterr()
    before = len(gateway.requests)
    assert run_main(gateway) == 0
    second = gateway.requests[before:]
    assert {r.url.path for r in second} <= {"/health/readiness", "/key/info"}, "no write on a rerun"
    assert "unchanged ['rag-service', 'rag-eval']" in capsys.readouterr().out


def test_b3_a_rejected_master_key_exits_two_with_a_class_name_only(
    gateway: FakeGateway, environ: None, capsys: pytest.CaptureFixture[str]
) -> None:
    gateway.master = "sk-a-different-master-key-1234567890"
    assert run_main(gateway) == 2
    out = capsys.readouterr()
    assert "rejected the master key (HTTP 401)" in out.err
    assert not gateway.calls("/key/generate") and not gateway.calls("/key/update")
    assert_no_secret_anywhere(out.out, out.err)


@pytest.mark.parametrize(
    ("readiness", "message"),
    [
        ((503, {"status": "unhealthy"}), "HTTP 503"),
        (
            (200, {"status": "healthy", "db": "Not connected", "litellm_version": "1"}),
            "not connected",
        ),
        (
            (200, {"status": "healthy", "db": "disconnected", "litellm_version": "1"}),
            "not connected",
        ),
        ((200, {"status": "healthy", "db": "stalled", "litellm_version": "1"}), "not connected"),
        ((200, {"status": "healthy", "litellm_version": "1"}), "not connected"),
        ((200, {"status": "healthy", "db": None, "litellm_version": "1"}), "not connected"),
        ((200, {"status": "starting", "db": "connected", "litellm_version": "1"}), "not healthy"),
        ((200, {"status": "healthy", "db": "connected"}), "litellm_version"),
        ((200, {"status": "healthy", "db": "connected", "litellm_version": ""}), "litellm_version"),
        ((200, ["not", "an", "object"]), "not a JSON object"),
    ],
)
def test_b4_a_gateway_that_is_not_ready_exits_two_before_any_key_call(
    gateway: FakeGateway,
    environ: None,
    capsys: pytest.CaptureFixture[str],
    readiness: tuple[int, Any],
    message: str,
) -> None:
    gateway.readiness = readiness
    assert run_main(gateway) == 2
    assert message in capsys.readouterr().err
    assert {r.url.path for r in gateway.requests} == {"/health/readiness"}


def test_readiness_is_asked_without_any_credential(gateway: FakeGateway, environ: None) -> None:
    run_main(gateway)
    readiness = gateway.calls("/health/readiness")[0]
    assert "authorization" not in readiness.headers


def test_b4_an_unreachable_gateway_exits_two_with_the_exception_class_only(
    environ: None, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connect failed for http://gateway:4000 with sk-leaky-value")

    assert main(transport=httpx.MockTransport(refuse)) == 2
    err = capsys.readouterr().err
    assert "ConnectError" in err and "sk-leaky-value" not in err and "gateway:4000" not in err


def test_b5_a_rejected_caller_chosen_key_exits_two_and_names_the_fallback(
    gateway: FakeGateway, environ: None, capsys: pytest.CaptureFixture[str]
) -> None:
    gateway.generate_status = 400
    assert run_main(gateway) == 2
    err = capsys.readouterr().err
    assert "HTTP 400" in err and "host script" in err and "option C" in err
    assert not gateway.keys
    assert_no_secret_anywhere(err)


def test_b5b_a_failed_update_exits_two(gateway: FakeGateway, environ: None) -> None:
    gateway.seed(SERVICE_KEY, key_alias="rag-service", models=["x"], allowed_routes=["/v1/models"])
    gateway.update_status = 400
    assert run_main(gateway) == 2


@pytest.mark.parametrize(
    ("store", "field"),
    [
        (lambda info: {k: v for k, v in info.items() if k != "allowed_routes"}, "allowed_routes"),
        (lambda info: info | {"models": ["fast", "smart", "embed", "extra"]}, "models"),
        (lambda info: info | {"max_budget": 1000.0}, "max_budget"),
        (lambda info: info | {"max_budget": None}, "max_budget"),
        (lambda info: info | {"budget_duration": None}, "budget_duration"),
        (lambda info: info | {"key_alias": "other"}, "key_alias"),
        (lambda info: info | {"allowed_routes": ["/v1/models"]}, "allowed_routes"),
        (lambda info: info | {"models": None}, "models"),
    ],
)
def test_b6_a_read_back_that_differs_or_lacks_a_policy_field_exits_two(
    gateway: FakeGateway,
    environ: None,
    capsys: pytest.CaptureFixture[str],
    store: Callable[[dict[str, Any]], dict[str, Any]],
    field: str,
) -> None:
    gateway.store = store
    assert run_main(gateway) == 2
    err = capsys.readouterr().err
    assert "read-back" in err and field in err


def test_b6_a_key_that_vanishes_after_creation_exits_two(
    gateway: FakeGateway, environ: None, capsys: pytest.CaptureFixture[str]
) -> None:
    original = gateway.__call__

    def vanishing(request: httpx.Request) -> httpx.Response:
        response = original(request)
        if request.url.path == "/key/generate":
            gateway.keys.clear()
        return response

    assert main(transport=httpx.MockTransport(vanishing)) == 2
    assert "not found after created" in capsys.readouterr().err


def test_b7_no_key_value_ever_reaches_stdout_stderr_logs_or_a_url(
    gateway: FakeGateway,
    environ: None,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    gateway.seed(SERVICE_KEY, key_alias="rag-service", models=["x"], allowed_routes=["/v1/models"])
    assert run_main(gateway) == 0
    gateway.generate_status = 500
    gateway.keys.clear()
    run_main(gateway)  # a failing run too
    out = capsys.readouterr()
    assert_no_secret_anywhere(out.out, out.err, caplog.text)
    for request in gateway.requests:
        assert MASTER not in str(request.url) and SERVICE_KEY not in str(request.url)
        assert EVAL_KEY not in str(request.url)
        if request.url.path == "/key/info":
            assert request.url.params["key"] in {key_digest(SERVICE_KEY), key_digest(EVAL_KEY)}
        if request.url.path != "/health/readiness":
            assert request.headers["authorization"] == f"Bearer {MASTER}"
    for request in gateway.calls("/key/generate") + gateway.calls("/key/update"):
        assert MASTER not in request.content.decode()


def test_the_lookup_sends_the_sha256_of_the_key_not_the_key(
    gateway: FakeGateway, environ: None
) -> None:
    run_main(gateway)
    sent = {r.url.params["key"] for r in gateway.calls("/key/info")}
    assert sent == {hashlib.sha256(v.encode()).hexdigest() for v in (SERVICE_KEY, EVAL_KEY)}
    assert key_digest(SERVICE_KEY) == hashlib.sha256(SERVICE_KEY.encode()).hexdigest()


@pytest.mark.parametrize("status", [400, 403, 401, 500])
def test_an_unexpected_lookup_status_is_never_read_as_absent(
    gateway: FakeGateway, environ: None, capsys: pytest.CaptureFixture[str], status: int
) -> None:
    gateway.lookup_status = status
    assert run_main(gateway) == 2
    assert not gateway.calls("/key/generate"), "only 404 means absent"
    capsys.readouterr()


@pytest.mark.parametrize("status", ["deleted", "expired", "revoked", None])
def test_a_key_that_is_not_active_is_not_revived(
    gateway: FakeGateway, environ: None, capsys: pytest.CaptureFixture[str], status: str | None
) -> None:
    gateway.seed(SERVICE_KEY, key_alias="rag-service")
    gateway.keys[key_digest(SERVICE_KEY)]["status"] = status
    assert run_main(gateway) == 2
    assert "not active" in capsys.readouterr().err
    assert not gateway.calls("/key/update") and not gateway.calls("/key/generate")


def test_a_lookup_response_without_an_info_object_is_an_error(
    gateway: FakeGateway, environ: None, capsys: pytest.CaptureFixture[str]
) -> None:
    def odd(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health/readiness":
            return httpx.Response(200, json=READY)
        return httpx.Response(200, json={"key": "x"})

    assert main(transport=httpx.MockTransport(odd)) == 2
    assert "no 'info' object" in capsys.readouterr().err


# --- refusals that protect the master key ---


def write_policy(tmp_path: Path, mutate: Callable[[dict[str, Any]], None]) -> Path:
    document = copy.deepcopy(yaml.safe_load(REAL_POLICY.read_text(encoding="utf-8")))
    mutate(document)
    path = tmp_path / "policy.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d["keys"][0].update(models=["fast", "*"]), "wildcard"),
        (lambda d: d["keys"][0].update(models=["gpt-*"]), "wildcard"),
        (lambda d: d["keys"][0].update(models=[]), "non-empty"),
        (lambda d: d["keys"][0].update(allowed_routes=["/key/generate"]), "allowed_routes"),
        (lambda d: d["keys"][0].update(allowed_routes=["llm_api_routes"]), "allowed_routes"),
        (lambda d: d["keys"][0].update(allowed_routes=["/v1/*"]), "allowed_routes"),
        (lambda d: d["keys"][0].update(allowed_routes=[]), "non-empty"),
        (lambda d: d["keys"][0].update(secret="../../etc/passwd"), "secret file name"),
        (lambda d: d["keys"][0].update(secret="gateway_master_key"), "master key secret"),
        (lambda d: d["keys"][0].update(max_budget=0), "max_budget"),
        (lambda d: d["keys"][0].update(max_budget=True), "max_budget"),
        (lambda d: d["keys"][0].update(max_budget=float("inf")), "max_budget"),
        (lambda d: d["keys"][0].update(budget_duration="forever"), "budget_duration"),
        (lambda d: d["keys"][0].pop("budget_duration"), "budget_duration"),
        (lambda d: d["keys"][0].update(team_id="t"), "unknown fields"),
        (lambda d: d["keys"][1].update(name=d["keys"][0]["name"]), "unique"),
        (lambda d: d["keys"][1].update(secret=d["keys"][0]["secret"]), "unique"),
        (lambda d: d.update(version=2), "version: 1"),
        (lambda d: d.update(extra=True), "only 'version' and 'keys'"),
        (lambda d: d.update(keys=[]), "no keys"),
    ],
)
def test_the_policy_is_validated_by_the_bootstrap_itself(
    tmp_path: Path, mutate: Callable[[dict[str, Any]], None], message: str
) -> None:
    with pytest.raises(BootstrapError, match=message):
        load_policy(write_policy(tmp_path, mutate))


def test_an_unreadable_or_garbled_policy_is_a_refusal_not_a_crash(tmp_path: Path) -> None:
    with pytest.raises(BootstrapError, match="cannot read"):
        load_policy(tmp_path / "absent.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("keys: [unclosed", encoding="utf-8")
    with pytest.raises(BootstrapError, match="cannot read"):
        load_policy(bad)
    bad.write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(BootstrapError, match="version: 1"):
        load_policy(bad)


def call(
    gateway: FakeGateway,
    values: dict[str, str],
    master: str = MASTER,
    base_url: str = "http://gateway:4000",
) -> Any:
    return run_bootstrap(
        load_policy(REAL_POLICY),
        master_key=master,
        key_values=values,
        base_url=base_url,
        transport=httpx.MockTransport(gateway),
    )


@pytest.mark.parametrize(
    ("values", "master", "message"),
    [
        (
            {"gateway_api_key": MASTER, "gateway_eval_api_key": EVAL_KEY},
            MASTER,
            "holds the master key",
        ),
        ({"gateway_api_key": SERVICE_KEY, "gateway_eval_api_key": SERVICE_KEY}, MASTER, "same key"),
        (
            {"gateway_api_key": "service-key-without-prefix-123", "gateway_eval_api_key": EVAL_KEY},
            MASTER,
            "sk-",
        ),
        ({"gateway_api_key": "sk-short", "gateway_eval_api_key": EVAL_KEY}, MASTER, "at least 16"),
        (
            {"gateway_api_key": "sk-has space-in-the-value-1234", "gateway_eval_api_key": EVAL_KEY},
            MASTER,
            "sk-",
        ),
        (
            {"gateway_api_key": "sk-non-ascii-é-value-12345", "gateway_eval_api_key": EVAL_KEY},
            MASTER,
            "ASCII",
        ),
        (
            {"gateway_api_key": "sk-ctrl\tchar-in-value-12345", "gateway_eval_api_key": EVAL_KEY},
            MASTER,
            "printable",
        ),
        (
            {"gateway_api_key": SERVICE_KEY, "gateway_eval_api_key": EVAL_KEY},
            "sk-short",
            "master key",
        ),
        (
            {"gateway_api_key": SERVICE_KEY, "gateway_eval_api_key": EVAL_KEY},
            "no-prefix-master-key-12345",
            "master key",
        ),
        ({"gateway_api_key": SERVICE_KEY}, MASTER, "no value for secret"),
    ],
)
def test_bad_key_values_are_refused_before_any_request(
    gateway: FakeGateway, values: dict[str, str], master: str, message: str
) -> None:
    with pytest.raises(BootstrapError, match=message) as refusal:
        call(gateway, values, master)
    assert gateway.requests == []
    for secret in (master, *values.values()):
        assert secret not in str(refusal.value), "a refusal must never echo a key value"


@pytest.mark.parametrize(
    "url",
    [
        "http://gateway.example.com:4000",
        "http://10.0.0.5:4000",
        "ftp://gateway:4000",
        "http://user:pass@gateway:4000",
        "http://gateway:4000/path",
        "http://2130706433:4000",
        "http://0x7f000001:4000",
        "http://02130706433:4000",
        "http://0177000001:4000",
        "http://0x7f.1:4000",
        "http://127.000.000.001:4000",
        "http://017700000001:4000",
        "http://167772165:4000",
        "http://0x0a000005:4000",
        "http://0X0A000005:4000",
        "http://2147483648:4000",
        "http://3232235777:4000",
        "http://10.0.0.5:4000",
        "http://192.168.1.1:4000",
        "http://127.1:4000",
        "http://0.0.0.0:4000",
        "http://[2001:db8::1]:4000",
        "http://[fd00::5]:4000",
        "http://[::ffff:10.0.0.5]:4000",
        "http://4294967296:4000",
        "http://99999999999999999999:4000",
        "http://gateway.:4000",
        "http://1gateway:4000",
        "http://gateway:4000?x=1",
        "http://gateway:4000#frag",
        "gateway:4000",
        "",
        "http://",
    ],
)
def test_the_master_key_never_travels_to_an_unsafe_url(gateway: FakeGateway, url: str) -> None:
    with pytest.raises(BootstrapError):
        call(
            gateway,
            {"gateway_api_key": SERVICE_KEY, "gateway_eval_api_key": EVAL_KEY},
            base_url=url,
        )
    assert gateway.requests == []


@pytest.mark.parametrize(
    "url",
    [
        "http://gateway:4000",
        "http://localhost:4000/",
        "http://127.0.0.1:54000",
        "http://[::1]:4000",
        "http://127.0.0.2:4000",
        "http://rag-gateway:4000",
        "https://gateway.example.com",
        "https://10.0.0.5:4000",
    ],
)
def test_safe_urls_are_accepted(url: str) -> None:
    assert check_gateway_url(url) == url.rstrip("/")


def test_missing_or_unreadable_secret_files_are_a_refusal(
    gateway: FakeGateway, environ: None, secrets_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (secrets_dir / "gateway_eval_api_key").unlink()
    assert run_main(gateway) == 2
    assert "cannot read secret 'gateway_eval_api_key'" in capsys.readouterr().err
    assert gateway.requests == []


def test_a_trailing_newline_in_a_secret_file_is_dropped_and_other_whitespace_refused(
    gateway: FakeGateway, environ: None, secrets_dir: Path
) -> None:
    (secrets_dir / "gateway_api_key").write_text(SERVICE_KEY + "\n", encoding="utf-8")
    assert run_main(gateway) == 0
    assert key_digest(SERVICE_KEY) in gateway.keys
    (secrets_dir / "gateway_api_key").write_text(SERVICE_KEY + " ", encoding="utf-8")
    assert run_main(FakeGateway()) == 2


def test_an_unexpected_error_exits_two_with_the_class_name_only(
    environ: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError(f"surprise carrying {MASTER}")

    monkeypatch.setattr(bootstrap, "run_bootstrap", boom)
    assert main() == 2
    err = capsys.readouterr().err
    assert "RuntimeError" in err and MASTER not in err


def test_differences_names_every_field_that_is_missing_or_wrong() -> None:
    service, _ = policy_keys()
    assert differences({}, service) == [
        "key_alias",
        "models",
        "allowed_routes",
        "max_budget",
        "budget_duration",
    ]
    exact = {
        "key_alias": "rag-service",
        "models": ["embed", "smart", "fast"],
        "allowed_routes": ["/v1/models", "/v1/chat/completions", "/v1/embeddings"],
        "max_budget": 25,
        "budget_duration": "30d",
    }
    assert differences(exact, service) == []
    assert differences(exact | {"max_budget": True}, service) == ["max_budget"]
    assert differences(exact | {"models": ["fast", "smart", "embed", "judge"]}, service) == [
        "models"
    ]


# --- transport hardening and secret-free errors on every path ---


class RecordingClient(httpx.Client):
    created: list[dict[str, Any]] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        RecordingClient.created.append(dict(kwargs))
        super().__init__(*args, **kwargs)


def test_the_http_client_never_follows_redirects_trusts_the_environment_or_waits_forever(
    gateway: FakeGateway, environ: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    RecordingClient.created = []
    monkeypatch.setattr(httpx, "Client", RecordingClient)
    assert run_main(gateway) == 0
    (kwargs,) = RecordingClient.created
    assert kwargs["follow_redirects"] is False
    assert kwargs["trust_env"] is False
    timeout = kwargs["timeout"]
    assert isinstance(timeout, httpx.Timeout)
    assert None not in (timeout.connect, timeout.read, timeout.write, timeout.pool)


def test_a_redirect_is_not_followed_and_fails_the_run(
    gateway: FakeGateway, environ: None, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[str] = []

    def redirecting(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/health/readiness":
            return httpx.Response(200, json=READY)
        if request.url.path == "/key/info":
            return httpx.Response(307, headers={"Location": "http://elsewhere.invalid/key/info"})
        return httpx.Response(500)

    assert main(transport=httpx.MockTransport(redirecting)) == 2
    assert seen == ["/health/readiness", "/key/info"], "the redirect target was never requested"
    err = capsys.readouterr().err
    assert "HTTP 307" in err and "elsewhere.invalid" not in err


def test_ambient_proxy_variables_are_ignored(
    environ: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A real socket this time: with trust_env on, the request would go to the dead proxy.
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    hits: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - http.server API
            hits.append(self.path.split("?")[0])
            if self.path.startswith("/health/readiness"):
                body = json.dumps(READY).encode()
                self.send_response(200)
            else:
                body = b"{}"
                self.send_response(401)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            return None

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
            monkeypatch.setenv(name, "http://127.0.0.1:1")
        monkeypatch.setenv("NO_PROXY", "")
        monkeypatch.setenv("GATEWAY_BOOTSTRAP_URL", f"http://127.0.0.1:{server.server_port}")
        assert main() == 2
    finally:
        server.shutdown()
        server.server_close()
    assert hits == ["/health/readiness", "/key/info"]
    assert "rejected the master key (HTTP 401)" in capsys.readouterr().err


CANARY_MASTER = "sk-canary-master-" + "q9Z" * 8
CANARY_SERVICE = "sk-canary-service-" + "w3X" * 8
CANARY_EVAL = "sk-canary-eval-" + "r5T" * 8
CANARIES = (CANARY_MASTER, CANARY_SERVICE, CANARY_EVAL)


def leaky(exc: Exception) -> Exception:
    return type(exc)(f"{exc} {' '.join(CANARIES)} http://gateway:4000/key/info?key=x")


def scenario_handler(name: str) -> Callable[[httpx.Request], httpx.Response]:
    canary = FakeGateway(master=CANARY_MASTER)

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = {"error": " ".join(CANARIES)}
        if name == "readiness_503" and path == "/health/readiness":
            return httpx.Response(503, json=body)
        if name == "readiness_html" and path == "/health/readiness":
            return httpx.Response(200, text="<html>" + " ".join(CANARIES))
        if name == "readiness_timeout" and path == "/health/readiness":
            raise leaky(httpx.ReadTimeout("timed out"))
        if name == "connect_error" and path == "/health/readiness":
            raise leaky(httpx.ConnectError("refused"))
        if name == "lookup_500" and path == "/key/info":
            return httpx.Response(500, json=body)
        if name == "lookup_html" and path == "/key/info":
            return httpx.Response(200, text="<html>" + " ".join(CANARIES))
        if name == "lookup_timeout" and path == "/key/info":
            raise leaky(httpx.ReadTimeout("timed out"))
        if name == "generate_400" and path == "/key/generate":
            return httpx.Response(400, json=body)
        if name == "generate_error" and path == "/key/generate":
            raise leaky(httpx.WriteError("broken"))
        if name == "update_400" and path == "/key/update":
            return httpx.Response(400, json=body)
        if name == "master_401" and path == "/key/info":
            return httpx.Response(401, json=body)
        if name == "readback_differs" and path == "/key/generate":
            response = canary(request)
            for digest in canary.keys:
                canary.keys[digest]["models"] = ["fast"]
            return response
        if name == "update_path":
            canary.seed(CANARY_SERVICE, key_alias="rag-service", models=["x"])
        return canary(request)

    return handler


@pytest.mark.parametrize(
    "scenario",
    [
        "readiness_503",
        "readiness_html",
        "readiness_timeout",
        "connect_error",
        "lookup_500",
        "lookup_html",
        "lookup_timeout",
        "generate_400",
        "generate_error",
        "update_path_400",
        "master_401",
        "readback_differs",
    ],
)
def test_every_failure_path_prints_no_key_value_url_or_response_body(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    scenario: str,
) -> None:
    caplog.set_level(logging.DEBUG)
    directory = tmp_path / "secrets"
    directory.mkdir()
    for secret, value in (
        ("gateway_master_key", CANARY_MASTER),
        ("gateway_api_key", CANARY_SERVICE),
        ("gateway_eval_api_key", CANARY_EVAL),
    ):
        (directory / secret).write_text(value, encoding="utf-8")
    monkeypatch.setenv("GATEWAY_POLICY_PATH", str(REAL_POLICY))
    monkeypatch.setenv("RAG_SECRETS_DIR", str(directory))
    monkeypatch.setenv("GATEWAY_BOOTSTRAP_URL", "http://gateway:4000")
    if scenario == "update_path_400":
        inner = scenario_handler("update_path")

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/key/update":
                return httpx.Response(400, json={"error": " ".join(CANARIES)})
            return inner(request)

    else:
        handler = scenario_handler(scenario)
    assert main(transport=httpx.MockTransport(handler)) == 2
    out = capsys.readouterr()
    assert out.err.startswith("gateway-bootstrap:") and out.out == ""
    blob = out.out + out.err + caplog.text
    for canary in CANARIES:
        assert canary not in blob
    assert "http://" not in out.err and "?key=" not in out.err and "<html>" not in blob


def test_read_back_that_is_wider_only_in_allowed_routes_fails(
    gateway: FakeGateway, environ: None, capsys: pytest.CaptureFixture[str]
) -> None:
    gateway.store = lambda info: (
        info | {"allowed_routes": [*info["allowed_routes"], "/key/generate"]}
    )
    assert run_main(gateway) == 2
    assert "allowed_routes" in capsys.readouterr().err
    service, _ = policy_keys()
    exact = {
        "key_alias": "rag-service",
        "models": ["fast", "smart", "embed"],
        "allowed_routes": ["/v1/chat/completions", "/v1/embeddings", "/v1/models"],
        "max_budget": 25.0,
        "budget_duration": "30d",
    }
    assert differences(exact, service) == []
    wider = exact | {"allowed_routes": [*exact["allowed_routes"], "/key/generate"]}
    assert differences(wider, service) == ["allowed_routes"]
    assert differences(exact | {"allowed_routes": exact["allowed_routes"][:2]}, service) == [
        "allowed_routes"
    ]


@pytest.mark.parametrize("budget", [24.9, 0.0, 1.0, 25.1, 26, 1e9])
def test_a_max_budget_that_is_not_exactly_the_policy_fails_in_both_directions(
    budget: float,
) -> None:
    service, _ = policy_keys()
    exact = {
        "key_alias": "rag-service",
        "models": ["fast", "smart", "embed"],
        "allowed_routes": ["/v1/chat/completions", "/v1/embeddings", "/v1/models"],
        "max_budget": budget,
        "budget_duration": "30d",
    }
    assert differences(exact, service) == ["max_budget"]


def test_a_read_back_with_a_lower_budget_than_the_policy_exits_two(
    gateway: FakeGateway, environ: None
) -> None:
    gateway.store = lambda info: info | {"max_budget": 1.0}
    assert run_main(gateway) == 2


@pytest.mark.parametrize(("length", "accepted"), [(14, False), (15, False), (16, True), (17, True)])
def test_the_key_length_boundary_is_sixteen_characters(
    gateway: FakeGateway, length: int, accepted: bool
) -> None:
    value = "sk-" + "a" * (length - 3)
    assert len(value) == length
    values = {"gateway_api_key": value, "gateway_eval_api_key": EVAL_KEY}
    if accepted:
        assert call(gateway, values).created
    else:
        with pytest.raises(BootstrapError, match="at least 16"):
            call(gateway, values)
        assert gateway.requests == []
