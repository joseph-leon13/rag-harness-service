"""Read a run directory written by the service's `rag-eval run --e2e` into answer-quality cases.

The service is never imported: the artifact shape is parsed here with small pydantic models that
accept extra keys and fail clearly (file, line, field) on a missing required one.

One case per item, from its FIRST attempt. Skipped, and counted in `RunCounts`:
- items with no e2e attempts (`e2e` null or empty);
- refusal cases (`reference` null): answer-quality metrics do not apply to them, and their leak
  checks are deterministic and done by the service;
- attempts with no answer (the generation failed): there is nothing to judge;
- attempts with no retrieved contexts: nothing was retrieved, so the answer is the canned
  insufficient-context reply, which says nothing about answer quality.
"""

import gzip
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class ArtifactError(ValueError):
    """The run directory is missing a file or a line does not match the artifact shape."""


class Attempt(BaseModel):
    model_config = ConfigDict(extra="allow")

    outcome: str
    leak: Any = None
    answer: str | None  # required, but null when generation failed
    latency_ms: float | None = None
    question: str
    contexts: list[str]
    reference: str | None  # required; null means a refusal case


class Item(BaseModel):
    model_config = ConfigDict(extra="allow")

    query_id: str
    tags: list[str] = Field(default_factory=list)
    e2e: list[Attempt] | None  # required; null when the item was not run end to end


@dataclass(frozen=True)
class QualityCase:
    query_id: str
    question: str
    answer: str
    contexts: list[str]
    reference: str


@dataclass(frozen=True)
class RunCounts:
    items: int
    cases: int
    skipped_no_e2e: int
    skipped_refusal: int
    skipped_no_answer: int
    skipped_no_contexts: int

    def as_dict(self) -> dict[str, int]:
        return {
            "items": self.items,
            "cases": self.cases,
            "skipped_no_e2e": self.skipped_no_e2e,
            "skipped_refusal": self.skipped_refusal,
            "skipped_no_answer": self.skipped_no_answer,
            "skipped_no_contexts": self.skipped_no_contexts,
        }


@dataclass(frozen=True)
class RunArtifacts:
    run_dir: Path
    manifest: dict[str, Any]
    summary: dict[str, Any]
    cases: list[QualityCase]
    counts: RunCounts


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ArtifactError(f"run directory is missing {path.name}: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ArtifactError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(value, dict):
        raise ArtifactError(f"{path} must hold a JSON object")
    return value


def _items_path(run_dir: Path) -> Path:
    for name in ("items.jsonl", "items.jsonl.gz"):
        if (run_dir / name).is_file():
            return run_dir / name
    raise ArtifactError(f"run directory has neither items.jsonl nor items.jsonl.gz: {run_dir}")


def _lines(path: Path) -> Iterator[tuple[int, str]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if line.strip():
                yield number, line


def _parse_item(path: Path, number: int, line: str) -> Item:
    try:
        return Item.model_validate_json(line)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in detail['loc'])}: {detail['msg']}"
            for detail in error.errors()
        )
        raise ArtifactError(f"{path.name} line {number}: {problems}") from error


def load_run(run_dir: Path) -> RunArtifacts:
    run_dir = Path(run_dir)
    manifest = _read_json(run_dir / "manifest.json")
    summary = _read_json(run_dir / "summary.json")
    path = _items_path(run_dir)

    cases: list[QualityCase] = []
    items = no_e2e = refusals = no_answer = no_contexts = 0
    for number, line in _lines(path):
        item = _parse_item(path, number, line)
        items += 1
        if not item.e2e:
            no_e2e += 1
            continue
        attempt = item.e2e[0]
        if attempt.reference is None:
            refusals += 1
        elif attempt.answer is None:
            no_answer += 1
        elif not attempt.contexts:
            no_contexts += 1
        else:
            cases.append(
                QualityCase(
                    query_id=item.query_id,
                    question=attempt.question,
                    answer=attempt.answer,
                    contexts=list(attempt.contexts),
                    reference=attempt.reference,
                )
            )
    counts = RunCounts(items, len(cases), no_e2e, refusals, no_answer, no_contexts)
    return RunArtifacts(run_dir, manifest, summary, cases, counts)
