"""Nothing private in the public repository: no local paths, tracker keys, private planning files,
personal mail addresses or credentials in any file that is or would be committed.

A tripwire for accidents, not a secret scanner: it knows the shapes below and no others."""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = {
    "a home directory": r"/(?:home|Users)/[A-Za-z0-9_][\w.-]*",
    "a tracker key": r"\bKH[I]-\d+",
    "a private planning file": r"(?<![\w])\.plans/\w",
    "a personal mail address": r"[\w.+-]+@(?:gmail|outlook|hotmail|proton|icloud)\.\w+",
    "a private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "a provider credential": r"\b(?:AKIA[0-9A-Z]{16}|sk-ant-[\w-]{20,}|gh[pousr]_[A-Za-z0-9]{30,})",
}
# (file, exact text): invented values that a test needs.
ALLOWED = {("tests/api/test_api_query_errors.py", "/home/" + "dev")}


def findings(name: str, text: str) -> list[str]:
    found = [f"{name} is a private path" for p in PRIVATE.values() if re.search(p, name)]
    for what, pattern in PRIVATE.items():
        for match in re.finditer(pattern, text):
            if (name, match.group()) not in ALLOWED:
                line = text.count("\n", 0, match.start()) + 1
                found.append(f"{name}:{line} contains {what}")  # never the value itself
    return found


def public_files() -> list[str]:
    """Tracked files, and new ones that are not ignored: a problem shows before the commit."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [name for name in listed.stdout.split("\0") if name]


def test_no_public_file_contains_private_text():
    names = public_files()
    assert "README.md" in names
    found = []
    for name in names:
        path = ROOT / name
        if path.is_file():  # a deletion that is not committed yet is still listed
            text = path.read_bytes().decode("utf-8", errors="replace")
            found += findings(name, text)

    assert found == []


@pytest.mark.parametrize(
    ("what", "text"),
    [
        ("a home directory", "see /home/" + "someone/project"),
        ("a home directory", "see /Users/" + "someone"),
        ("a tracker key", "KH" + "I-1234"),
        ("a private planning file", "see .plans" + "/NEXT.md"),
        ("a personal mail address", "someone@" + "gmail.com"),
        ("a private key", "-----BEGIN RSA " + "PRIVATE KEY-----"),
        ("a provider credential", "AKIA" + "A" * 16),
        ("a provider credential", "ghp_" + "a" * 36),
    ],
)
def test_each_shape_is_found_and_its_value_is_not_repeated(what, text):
    assert findings("x.md", f"first\n{text}") == [f"x.md:2 contains {what}"]
