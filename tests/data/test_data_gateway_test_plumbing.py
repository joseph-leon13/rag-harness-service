"""The Gateway smoke-test plumbing: loader skip behavior, opt-in marker, recorder."""

import json
import stat
from pathlib import Path

import pytest

from tests.gatewaytest import (
    GatewayTarget,
    gateway_marker_selected,
    load_gateway_target,
    write_observations,
)

URL_VAR, KEY_VAR, RECORD_VAR = (
    "RAG_TEST_GATEWAY_URL",
    "RAG_TEST_GATEWAY_API_KEY",
    "RAG_TEST_GATEWAY_RECORD",
)
KEY = "sk-test-service-key-0123456789"


@pytest.fixture(autouse=True)
def _no_ambient_gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (URL_VAR, KEY_VAR, RECORD_VAR):
        monkeypatch.delenv(name, raising=False)


def write_env(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / ".env.test"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_nothing_configured_means_no_gateway(tmp_path: Path) -> None:
    assert load_gateway_target(tmp_path / "missing.env") is None
    assert load_gateway_target(None) is None


def test_the_environment_alone_configures_the_target(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(URL_VAR, "http://127.0.0.1:54000/")
    monkeypatch.setenv(KEY_VAR, KEY)
    target = load_gateway_target(tmp_path / "missing.env")
    assert target == GatewayTarget(url="http://127.0.0.1:54000", api_key=KEY, record=False)


def test_the_env_file_alone_configures_the_target(tmp_path: Path) -> None:
    env_file = write_env(tmp_path, f"{URL_VAR}=http://127.0.0.1:54000", f"{KEY_VAR}={KEY}")
    target = load_gateway_target(env_file)
    assert target is not None and target.url == "http://127.0.0.1:54000" and target.api_key == KEY


def test_the_environment_wins_over_the_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env_file = write_env(tmp_path, f"{URL_VAR}=http://127.0.0.1:1", f"{KEY_VAR}=sk-from-the-file")
    monkeypatch.setenv(URL_VAR, "http://127.0.0.1:2")
    target = load_gateway_target(env_file)
    assert target is not None and target.url == "http://127.0.0.1:2"
    assert target.api_key == "sk-from-the-file"


@pytest.mark.parametrize(
    "lines",
    [
        (f"{URL_VAR}=http://127.0.0.1:54000",),
        (f"{KEY_VAR}={KEY}",),
        (f"{URL_VAR}=", f"{KEY_VAR}={KEY}"),
        (f"{URL_VAR}=http://127.0.0.1:54000", f"{KEY_VAR}="),
        ("RAG_TEST_DATABASE_URL=postgresql://x",),
    ],
)
def test_a_missing_or_empty_half_means_no_gateway(tmp_path: Path, lines: tuple[str, ...]) -> None:
    assert load_gateway_target(write_env(tmp_path, *lines)) is None


@pytest.mark.parametrize("url", ["127.0.0.1:54000", "ftp://127.0.0.1", "http://", "gateway"])
def test_a_malformed_url_is_a_loud_error_not_a_silent_skip(tmp_path: Path, url: str) -> None:
    env_file = write_env(tmp_path, f"{URL_VAR}={url}", f"{KEY_VAR}={KEY}")
    with pytest.raises(RuntimeError, match="RAG_TEST_GATEWAY_URL"):
        load_gateway_target(env_file)


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com:54000",
        "http://10.0.0.5:4000",
        "http://gateway.internal",
        "http://0.0.0.0:4000",
    ],
)
def test_plain_http_to_a_non_loopback_host_is_refused(tmp_path: Path, url: str) -> None:
    env_file = write_env(tmp_path, f"{URL_VAR}={url}", f"{KEY_VAR}={KEY}")
    with pytest.raises(RuntimeError, match="loopback"):
        load_gateway_target(env_file)


@pytest.mark.parametrize(
    "url",
    [
        "https://gateway.example.com",
        "http://localhost:4000",
        "http://[::1]:4000",
        "http://127.0.0.1",
    ],
)
def test_https_anywhere_and_http_on_loopback_are_accepted(tmp_path: Path, url: str) -> None:
    env_file = write_env(tmp_path, f"{URL_VAR}={url}", f"{KEY_VAR}={KEY}")
    assert load_gateway_target(env_file) is not None


def test_the_postgres_lines_in_the_same_file_do_not_disturb_the_loader(tmp_path: Path) -> None:
    env_file = write_env(
        tmp_path,
        "RAG_TEST_DATABASE_URL=postgresql://rag_app:x@127.0.0.1:55432/rag_test",
        f"{URL_VAR}=http://127.0.0.1:54000",
        f"{KEY_VAR}={KEY}",
    )
    assert load_gateway_target(env_file) is not None


def test_the_key_is_not_in_the_repr(tmp_path: Path) -> None:
    target = load_gateway_target(
        write_env(tmp_path, f"{URL_VAR}=http://127.0.0.1:54000", f"{KEY_VAR}={KEY}")
    )
    assert target is not None
    assert KEY not in repr(target)
    assert KEY not in str(target)


def test_recording_is_opt_in(tmp_path: Path) -> None:
    base = (f"{URL_VAR}=http://127.0.0.1:54000", f"{KEY_VAR}={KEY}")
    off = load_gateway_target(write_env(tmp_path, *base))
    on = load_gateway_target(write_env(tmp_path, *base, f"{RECORD_VAR}=1"))
    assert off is not None and off.record is False
    assert on is not None and on.record is True


@pytest.mark.parametrize(
    ("markexpr", "selected"),
    [
        ("gateway", True),
        ("gateway or postgres", True),
        ("postgres or (gateway)", True),
        ("", False),
        ("postgres", False),
        ("not gateway", False),
        ("not postgres and not gateway", False),
        ("gateways", False),
        ("not (gateway)", False),
        ("not (gateway or postgres)", False),
        ("(gateway)", True),
        ("not postgres", False),
        ("not postgres and not beir", False),
        ("gateway and not beir", True),
        ("gateway or beir", True),
        ("not gateway", False),
        ("   ", False),
    ],
)
def test_the_smoke_runs_only_when_the_marker_is_selected(markexpr: str, selected: bool) -> None:
    assert gateway_marker_selected(markexpr) is selected


@pytest.mark.parametrize(
    ("markexpr", "selected"),
    [
        ("upstream", True),
        ("upstream or gateway", True),
        ("gateway", False),
        ("not upstream", False),
        ("not gateway", False),
        ("", False),
    ],
)
def test_the_upstream_smoke_runs_only_when_its_marker_is_selected(
    markexpr: str, selected: bool
) -> None:
    assert gateway_marker_selected(markexpr, "upstream") is selected


def test_observations_are_written_sorted_and_hold_no_key(tmp_path: Path) -> None:
    path = tmp_path / "out" / "observed.json"
    write_observations(path, {"b": {"status": 401}, "a": {"status": 400, "error_type": "x"}})
    assert list(json.loads(path.read_text())) == ["a", "b"]
    assert path.read_text().endswith("\n")
    assert stat.S_IMODE(path.stat().st_mode) & 0o002 == 0
