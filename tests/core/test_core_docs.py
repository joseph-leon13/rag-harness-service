"""The documentation matches the repository: links resolve, every setting and flag is documented,
and the README's results are the committed baselines."""

import json
import re
from pathlib import Path

import pytest

from rag_harness_service.core.config import Settings
from rag_harness_service.core.flags import FlagName

ROOT = Path(__file__).resolve().parents[2]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
LINK = re.compile(r"\]\(([^)\s]+)\)")
README = (ROOT / "README.md").read_text(encoding="utf-8")
CONFIGURATION = (ROOT / "docs" / "CONFIGURATION.md").read_text(encoding="utf-8")


def anchors(text: str) -> set[str]:
    """GitHub's heading ids: lower case, punctuation dropped, spaces to hyphens."""
    headings = re.findall(r"^#+ (.+)$", text, re.M)
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}


def broken_links(page: Path) -> list[str]:
    broken = []
    for link in LINK.findall(page.read_text(encoding="utf-8")):
        if re.match(r"[a-z]+:", link):
            continue  # an external address: not checked
        path, _, anchor = link.partition("#")
        target = (page.parent / path).resolve() if path else page
        if not target.exists():
            broken.append(link)
        elif anchor and anchor not in anchors(target.read_text(encoding="utf-8")):
            broken.append(link)
    return broken


@pytest.mark.parametrize("page", PAGES, ids=lambda page: str(page.relative_to(ROOT)))
def test_every_relative_link_and_anchor_resolves(page: Path) -> None:
    assert broken_links(page) == []


def test_a_missing_file_and_a_missing_heading_are_reported(tmp_path: Path) -> None:
    (tmp_path / "b.md").write_text("# Real heading\n")
    page = tmp_path / "a.md"
    page.write_text("[x](b.md#real-heading) [y](b.md#gone) [z](c.md) [w](https://example.com)")

    assert broken_links(page) == ["b.md#gone", "c.md"]


def test_every_decision_record_is_in_the_readme() -> None:
    records = {f"docs/adr/{path.name}" for path in (ROOT / "docs" / "adr").glob("*.md")}

    assert records and records <= set(LINK.findall(README))


def test_every_setting_and_flag_is_documented() -> None:
    names = {name.upper() for name in Settings.model_fields} | {flag.value for flag in FlagName}

    assert {name for name in names if f"`{name}`" not in CONFIGURATION} == set()


@pytest.mark.parametrize(
    ("row", "dataset", "metric"),
    [
        ("SciFact, nDCG@10", "scifact", "ndcg@10"),
        ("SciFact, Recall@10", "scifact", "recall@10"),
        ("NFCorpus, nDCG@10", "nfcorpus", "ndcg@10"),
        ("NFCorpus, Recall@10", "nfcorpus", "recall@10"),
        ("FiQA, nDCG@10", "fiqa", "ndcg@10"),
        ("FiQA, Recall@10", "fiqa", "recall@10"),
        ("Synthetic multi-tenant, nDCG@10", "synthetic-tech", "ndcg@10"),
    ],
)
def test_the_results_table_is_the_committed_baselines(row: str, dataset: str, metric: str) -> None:
    def mean(leg: str) -> float:
        summary = ROOT / "benchmarks" / "baselines" / f"{leg}-{dataset}" / "summary.json"
        return json.loads(summary.read_text(encoding="utf-8"))["metrics"][metric]["mean"]

    line = next(line for line in README.splitlines() if line.startswith(f"| {row} "))
    cells = [cell.strip(" *") for cell in line.strip("|").split("|")]
    legs = [mean(leg) for leg in ("dense", "lexical", "hybrid")]

    assert cells[2:5] == [f"{value:.3f}" for value in legs]
    assert cells[5].startswith(f"{legs[2] - legs[0]:+.3f} ")
