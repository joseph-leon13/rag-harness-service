"""Run artifacts on disk: `<runs>/<dataset>/<config_hash[:12]>/<run_id>/` holding `manifest.json`,
`items.jsonl` and `summary.json`.

A run is immutable. It is written into a staging directory next to its final place (each file via a
temp file and a rename) and the directory is renamed into place last, so a reader never sees a
partial run and a crash leaves only a `.partial` directory. `freeze` publishes the same three files
under `benchmarks/baselines/<name>/` with `items.jsonl.gz` (gzip with a zero mtime, so a re-freeze
of the same run is byte-identical and a PR diff shows only real changes).

Credentials never reach an artifact: the environment block only accepts `host:port/db` and
`scheme://host:port` (see `schemas.py`), and `redact_location` / `redact_endpoint` are the only
way to turn a connection URL into those.
"""

import gzip
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final
from urllib.parse import urlsplit

from pydantic import BaseModel

from rag_harness_service.evals.datasets.model import DATASET_NAME_RE
from rag_harness_service.evals.schemas import ItemResult, RunManifest, RunSummary

MANIFEST_FILE: Final = "manifest.json"
ITEMS_FILE: Final = "items.jsonl"
ITEMS_GZ_FILE: Final = "items.jsonl.gz"
SUMMARY_FILE: Final = "summary.json"

_RUN_ID_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_CONFIG_HASH_RE: Final = re.compile(r"^[A-Za-z0-9]{12,128}$")
_BASELINE_NAME_RE: Final = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


@dataclass(frozen=True, slots=True)
class RunData:
    manifest: RunManifest
    items: list[ItemResult]
    summary: RunSummary


def redact_location(url: str) -> str:
    """`postgresql://user:secret@host:5432/db?sslmode=x` -> `host:5432/db`.

    Refuses anything that is not a URL with a host and one database segment. Error messages never
    echo the input: it may hold a password.
    """
    try:
        parts = urlsplit(url.strip())
        host = parts.hostname
        port = parts.port
    except ValueError:
        raise ValueError("not a database URL") from None
    database = parts.path.removeprefix("/")
    if not parts.scheme or not host or not database or "/" in database or "@" in database:
        raise ValueError("not a database URL: need scheme://[user@]host[:port]/dbname")
    if ":" in host or any(ch.isspace() for ch in host + database):
        raise ValueError("not a database URL: host or database name is malformed")
    return f"{host}:{port}/{database}" if port is not None else f"{host}/{database}"


def redact_endpoint(url: str) -> str:
    """`https://key@host:4000/v1/path` -> `https://host:4000` (scheme, host and port only)."""
    try:
        parts = urlsplit(url.strip())
        host = parts.hostname
        port = parts.port
    except ValueError:
        raise ValueError("not an HTTP endpoint URL") from None
    if parts.scheme not in {"http", "https"} or not host or ":" in host:
        raise ValueError("not an HTTP endpoint URL: need http(s)://host[:port]")
    return f"{parts.scheme}://{host}:{port}" if port is not None else f"{parts.scheme}://{host}"


def _dump(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(mode="json")


def _json_line(data: dict[str, Any], *, indent: int | None = None) -> str:
    return json.dumps(data, sort_keys=True, indent=indent, allow_nan=False, ensure_ascii=False)


def _atomic_write(path: Path, data: bytes) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def _remove_tree(directory: Path) -> None:
    for child in directory.iterdir():
        if child.is_dir() and not child.is_symlink():
            _remove_tree(child)
        else:
            child.unlink()
    directory.rmdir()


def _publish(files: dict[str, bytes], final_dir: Path) -> Path:
    """Write `files` into a staging directory and rename it to `final_dir` (which must not
    exist: published artifacts are immutable)."""
    if final_dir.exists():
        raise FileExistsError(f"refusing to overwrite {final_dir}")
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = final_dir.with_name(final_dir.name + ".partial")
    if staging.exists():
        _remove_tree(staging)  # debris of a crashed earlier write
    staging.mkdir()
    for name, data in files.items():
        _atomic_write(staging / name, data)
    staging.rename(final_dir)
    return final_dir


def run_directory(runs_root: Path, manifest: RunManifest) -> Path:
    """`<runs>/<dataset>/<config_hash[:12]>/<run_id>`, refusing a component that could escape."""
    if not DATASET_NAME_RE.fullmatch(manifest.dataset.name):
        raise ValueError("dataset name is not a valid directory component")
    if not _CONFIG_HASH_RE.fullmatch(manifest.config_hash):
        raise ValueError("config_hash is not a valid directory component")
    if not _RUN_ID_RE.fullmatch(manifest.run_id):
        raise ValueError("run_id is not a valid directory component")
    return runs_root / manifest.dataset.name / manifest.config_hash[:12] / manifest.run_id


def _check_consistent(
    manifest: RunManifest, items: Sequence[ItemResult], summary: RunSummary
) -> None:
    if summary.run_id != manifest.run_id or summary.config_hash != manifest.config_hash:
        raise ValueError("summary does not belong to this manifest (run_id or config_hash)")
    if summary.dataset != manifest.dataset:
        raise ValueError("summary and manifest name different datasets")
    ids = [item.query_id for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError("items repeat a query_id")


def write_run(
    runs_root: Path, manifest: RunManifest, items: Sequence[ItemResult], summary: RunSummary
) -> Path:
    _check_consistent(manifest, items, summary)
    items_text = "".join(_json_line(_dump(item)) + "\n" for item in items)
    return _publish(
        {
            MANIFEST_FILE: (_json_line(_dump(manifest), indent=2) + "\n").encode(),
            ITEMS_FILE: items_text.encode(),
            SUMMARY_FILE: (_json_line(_dump(summary), indent=2) + "\n").encode(),
        },
        run_directory(runs_root, manifest),
    )


def load_run(directory: Path) -> RunData:
    """Read and validate a run or a frozen baseline (`items.jsonl` or `items.jsonl.gz`)."""
    manifest = RunManifest.model_validate_json((directory / MANIFEST_FILE).read_bytes())
    summary = RunSummary.model_validate_json((directory / SUMMARY_FILE).read_bytes())
    gz_path = directory / ITEMS_GZ_FILE
    raw = gzip.decompress(gz_path.read_bytes()) if gz_path.exists() else None
    if raw is None:
        raw = (directory / ITEMS_FILE).read_bytes()
    # LF only: splitlines() would also cut a line at a raw U+2028, U+2029 or U+0085 in a string
    items = [
        ItemResult.model_validate_json(line) for line in raw.decode().split("\n") if line.strip()
    ]
    _check_consistent(manifest, items, summary)
    return RunData(manifest=manifest, items=items, summary=summary)


def freeze(
    run_dir: Path, baselines_root: Path, name: str, *, include_answer_text: bool = False
) -> Path:
    """Copy a validated run to `<baselines>/<name>/` with `items.jsonl.gz`. Never overwrites.
    A run with answer attempts holds question and passage text and is refused unless
    `include_answer_text` says the text may be published."""
    if not _BASELINE_NAME_RE.fullmatch(name):
        raise ValueError("baseline name must match ^[a-z0-9][a-z0-9._-]{0,63}$")
    run = load_run(run_dir)  # refuses a run that does not validate
    if not include_answer_text and any(item.e2e for item in run.items):
        raise ValueError(
            "this run holds question and passage text (answer attempts); "
            "pass include_answer_text to freeze it anyway"
        )
    items_text = "".join(_json_line(_dump(item)) + "\n" for item in run.items)
    return _publish(
        {
            MANIFEST_FILE: (_json_line(_dump(run.manifest), indent=2) + "\n").encode(),
            ITEMS_GZ_FILE: gzip.compress(items_text.encode(), mtime=0),
            SUMMARY_FILE: (_json_line(_dump(run.summary), indent=2) + "\n").encode(),
        },
        baselines_root / name,
    )
