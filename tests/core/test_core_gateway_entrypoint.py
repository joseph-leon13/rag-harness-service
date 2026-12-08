"""The Gateway wrapper entrypoint (docker/litellm/entrypoint.sh), run for real with /bin/sh.

It resolves *_FILE secrets for the listed names, refuses ambiguity and absence, never prints a
value, and execs the image entrypoint it is given. No container is needed: the wrapped command here
is a tiny shell snippet that prints what the process would have inherited.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "docker" / "litellm" / "entrypoint.sh"
SECRET = "sk-super-secret-VALUE-0123456789"
# Prints NAME=<value> for each name given as an argument, then exits with the code in EXIT_CODE.
PRINTER = [
    "sh",
    "-c",
    'for n in "$@"; do eval "v=\\${$n-<unset>}"; printf "%s=%s\\n" "$n" "$v"; done;'
    ' exit "${EXIT_CODE:-0}"',
    "printer",
]


# The image's /bin/sh is unknown until a real boot; run the same tests under every POSIX shell this
# machine has (dash and busybox ash are the likely ones). Missing shells are skipped, with a reason.
SHELLS = {"sh": ["sh"], "dash": ["dash"], "busybox-ash": ["busybox", "sh"]}
SHELL: list[str] = ["sh"]


@pytest.fixture(autouse=True, params=list(SHELLS))
def shell(request: pytest.FixtureRequest) -> list[str]:
    command = SHELLS[request.param]
    if shutil.which(command[0]) is None:
        pytest.skip(
            f"{command[0]} is not installed on this machine, so {request.param} is untested"
        )
    SHELL[:] = command
    return command


def run(
    env: dict[str, str],
    *args: str,
    wrapped: list[str] | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    base = {"PATH": "/usr/bin:/bin"}
    command = [*SHELL, str(SCRIPT), *(wrapped if wrapped is not None else [*PRINTER, *args])]
    return subprocess.run(
        command, env=base | env, capture_output=True, text=True, timeout=20, cwd=cwd
    )


def contract(**extra: str) -> dict[str, str]:
    return {
        "GATEWAY_FILE_ENV": "TOKEN OTHER",
        "GATEWAY_REQUIRED_ENV": "TOKEN",
    } | extra


def test_the_script_is_posix_sh_and_executable() -> None:
    assert SCRIPT.read_text(encoding="utf-8").startswith("#!/bin/sh\n")
    assert SCRIPT.stat().st_mode & 0o111
    assert subprocess.run([*SHELL, "-n", str(SCRIPT)]).returncode == 0
    # Without -e a failed read would continue, without -u an unset name would expand silently,
    # without -f the unquoted name lists would glob.
    assert "\nset -efu" in SCRIPT.read_text(encoding="utf-8")


def test_a_file_secret_becomes_the_variable_without_its_trailing_newline(tmp_path: Path) -> None:
    secret = tmp_path / "token"
    secret.write_text(SECRET + "\n", encoding="utf-8")
    result = run(contract(TOKEN_FILE=str(secret)), "TOKEN")
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"TOKEN={SECRET}\n"
    assert result.stderr == "", "a successful start prints nothing to stderr"


def test_shell_metacharacters_in_a_secret_are_kept_verbatim_never_evaluated(tmp_path: Path) -> None:
    tricky = "a$b `touch HACKED` \"q\" 'r' ;rm -rf x $(id) \\n"
    secret = tmp_path / "token"
    secret.write_text(tricky, encoding="utf-8")
    result = run(contract(TOKEN_FILE=str(secret)), "TOKEN")
    assert result.stdout == f"TOKEN={tricky}\n"
    assert not (Path.cwd() / "HACKED").exists()


def test_unlisted_file_variables_are_left_alone(tmp_path: Path) -> None:
    # The image itself sets SSL_CERT_FILE: resolving every *_FILE would export SSL_CERT.
    secret = tmp_path / "token"
    secret.write_text(SECRET, encoding="utf-8")
    other = tmp_path / "other"
    other.write_text("contents-that-must-not-be-exported", encoding="utf-8")
    env = contract(TOKEN_FILE=str(secret), SSL_CERT_FILE=str(other))
    result = run(env, "TOKEN", "SSL_CERT", "SSL_CERT_FILE")
    assert "SSL_CERT=<unset>" in result.stdout
    assert f"SSL_CERT_FILE={other}" in result.stdout


def test_an_optional_secret_with_an_empty_file_is_skipped_but_a_required_one_fails(
    tmp_path: Path,
) -> None:
    token, other, empty = tmp_path / "token", tmp_path / "other", tmp_path / "empty"
    token.write_text(SECRET, encoding="utf-8")
    other.write_text("", encoding="utf-8")
    empty.write_text("", encoding="utf-8")
    ok = run(contract(TOKEN_FILE=str(token), OTHER_FILE=str(other)), "OTHER")
    assert ok.returncode == 0 and ok.stdout == "OTHER=<unset>\n"
    bad = run(contract(TOKEN_FILE=str(empty)), "TOKEN")
    assert bad.returncode == 64 and "empty file" in bad.stderr


@pytest.mark.parametrize(
    ("scenario", "message"),
    [
        ("both_set", "both set"),
        ("missing_file", "readable file"),
        ("directory", "readable file"),
        ("required_unset", "required variable TOKEN is not set"),
        ("no_required_list", "GATEWAY_REQUIRED_ENV is not set"),
        ("no_file_list", "GATEWAY_FILE_ENV is not set"),
        ("bad_name_in_list", "invalid name"),
        ("bad_required_name", "GATEWAY_REQUIRED_ENV holds an invalid name"),
    ],
)
def test_refusals_exit_64_with_a_message_that_never_contains_a_secret(
    tmp_path: Path, scenario: str, message: str
) -> None:
    secret = tmp_path / "token"
    secret.write_text(SECRET, encoding="utf-8")
    env = contract()
    if scenario == "both_set":
        env |= {"TOKEN_FILE": str(secret), "TOKEN": SECRET}
    elif scenario == "missing_file":
        env |= {"TOKEN_FILE": str(tmp_path / "absent")}
    elif scenario == "directory":
        env |= {"TOKEN_FILE": str(tmp_path)}
    elif scenario == "no_required_list":
        env.pop("GATEWAY_REQUIRED_ENV")
        env |= {"TOKEN_FILE": str(secret)}
    elif scenario == "no_file_list":
        env.pop("GATEWAY_FILE_ENV")
        env |= {"TOKEN_FILE": str(secret)}
    elif scenario == "bad_name_in_list":
        env |= {"GATEWAY_FILE_ENV": "TOKEN;touch INJECTED", "TOKEN_FILE": str(secret)}
    if scenario == "bad_required_name":
        env |= {"GATEWAY_REQUIRED_ENV": "TOKEN;touch INJECTED", "TOKEN_FILE": str(secret)}
    result = run(env, "TOKEN")
    assert result.returncode == 64, (result.stdout, result.stderr)
    assert message in result.stderr
    assert SECRET not in result.stdout + result.stderr
    assert not (Path.cwd() / "INJECTED").exists()


def test_a_plain_required_variable_needs_no_file() -> None:
    result = run(contract(TOKEN="plain-value"), "TOKEN")
    assert result.returncode == 0 and result.stdout == "TOKEN=plain-value\n"


def test_no_wrapped_command_is_a_usage_error() -> None:
    result = run(contract(), wrapped=[])
    assert result.returncode == 64 and "usage" in result.stderr


def test_it_execs_the_wrapped_command_and_passes_its_exit_code(tmp_path: Path) -> None:
    secret = tmp_path / "token"
    secret.write_text(SECRET, encoding="utf-8")
    result = run(contract(TOKEN_FILE=str(secret), EXIT_CODE="7"), "TOKEN")
    assert result.returncode == 7


def test_the_wrapped_command_replaces_the_wrapper_process(tmp_path: Path) -> None:
    # exec, not a child: the image entrypoint must be PID 1 so it receives SIGTERM directly.
    secret = tmp_path / "token"
    secret.write_text(SECRET, encoding="utf-8")
    env = {"PATH": "/usr/bin:/bin"} | contract(TOKEN_FILE=str(secret))
    process = subprocess.Popen(
        [*SHELL, str(SCRIPT), "sh", "-c", "echo $$"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    out, err = process.communicate(timeout=20)
    assert err == "" and int(out.strip()) == process.pid


@pytest.mark.parametrize("ending", ["\r\n", "\r", "\n\r\n", "\r\n\r\n", "\n\n"])
def test_trailing_cr_and_lf_are_stripped_like_the_bootstrap_reader(
    tmp_path: Path, ending: str
) -> None:
    from rag_harness_service.gateway.bootstrap import _read_secret

    secret = tmp_path / "token"
    secret.write_bytes((SECRET + ending).encode())
    result = run(contract(TOKEN_FILE=str(secret)), "TOKEN")
    assert result.stdout == f"TOKEN={SECRET}\n"
    assert _read_secret(tmp_path, "token") == SECRET


def test_an_interior_cr_is_kept_not_silently_removed(tmp_path: Path) -> None:
    secret = tmp_path / "token"
    secret.write_bytes(b"ab\rcd\n")
    # Length, not text: the capture layer would translate a CR into a newline.
    result = run(contract(TOKEN_FILE=str(secret)), wrapped=["sh", "-c", 'printf "%s" "${#TOKEN}"'])
    assert result.stdout == "5"


def test_name_lists_are_never_glob_expanded(tmp_path: Path) -> None:
    # With globbing on, `*` would expand to this directory's file names (TOKEN) and pass.
    (tmp_path / "TOKEN").write_text("x", encoding="utf-8")
    env = {"GATEWAY_FILE_ENV": "TOKEN", "GATEWAY_REQUIRED_ENV": "*", "TOKEN": "value"}
    result = run(env, "TOKEN", cwd=tmp_path)
    assert result.returncode == 64 and "invalid name" in result.stderr
