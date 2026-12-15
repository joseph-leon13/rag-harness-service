"""CI pins what it runs: each action by full commit SHA, the database image by digest."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
USES_RE = re.compile(r"^\s*-?\s*uses:\s*(\S+)", re.MULTILINE)
PINNED_ACTION_RE = re.compile(r"^[\w.-]+/[\w./-]+@[0-9a-f]{40}$")
IMAGE_RE = re.compile(r"^\s*image:\s*(\S+)", re.MULTILINE)


def action_problems(text: str) -> list[str]:
    uses = USES_RE.findall(text)
    if not uses:
        return ["no `uses:` lines found"]
    return [ref for ref in uses if not PINNED_ACTION_RE.fullmatch(ref)]


def test_every_action_is_pinned_by_full_commit_sha():
    assert action_problems(WORKFLOW.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize(
    "ref",
    [
        "actions/checkout@v4",
        "actions/checkout@main",
        "actions/checkout@11d5960",
        "./local-action",
        "docker://alpine:3",
    ],
)
def test_a_tag_branch_short_sha_or_unpinned_ref_is_refused(ref):
    assert action_problems(f"steps:\n  - uses: {ref}\n") == [ref]


def test_every_service_image_is_pinned_by_digest():
    images = IMAGE_RE.findall(WORKFLOW.read_text(encoding="utf-8"))
    assert images
    assert all(re.search(r"@sha256:[0-9a-f]{64}$", image) for image in images), images
