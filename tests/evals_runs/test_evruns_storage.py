"""Run storage: layout, atomic publication, freezing, and the no-credentials guarantee."""

import gzip
import json
from pathlib import Path

import pytest

from rag_harness_service.evals.runs import storage
from rag_harness_service.evals.runs.storage import (
    freeze,
    load_run,
    redact_endpoint,
    redact_location,
    run_directory,
    write_run,
)
from rag_harness_service.evals.schemas import EnvironmentInfo

QUERIES = {
    "q1": (["exact"], {"ndcg@10": 1.0, "hit@1": 1.0}),
    "q2": (["fuzzy"], {"ndcg@10": 0.5, "hit@1": 0.0}),
}


def _write(run, root: Path) -> Path:
    return write_run(root, run.manifest, run.items, run.summary)


def test_run_layout_and_round_trip(run_factory, tmp_path: Path) -> None:
    run = run_factory(QUERIES)

    directory = _write(run, tmp_path)

    assert directory == tmp_path / "tiny" / "c0ffee000000" / "run-a"
    assert sorted(p.name for p in directory.iterdir()) == [
        "items.jsonl",
        "manifest.json",
        "summary.json",
    ]
    assert load_run(directory) == run
    assert len((directory / "items.jsonl").read_text().splitlines()) == 2


def test_no_temp_or_staging_debris_is_left_behind(run_factory, tmp_path: Path) -> None:
    directory = _write(run_factory(QUERIES), tmp_path)

    leftovers = [p for p in tmp_path.rglob("*") if p.name.endswith((".tmp", ".partial"))]
    assert leftovers == [] and directory.is_dir()


def test_unicode_line_separators_inside_an_item_round_trip(run_factory, tmp_path: Path) -> None:
    # json.dumps(ensure_ascii=False) writes U+2028, U+2029 and U+0085 raw; they are not newlines
    run = run_factory({"q one": (["t\u0085x", "p y"], {"ndcg@10": 1.0})})
    directory = _write(run, tmp_path)

    assert " " in (directory / "items.jsonl").read_text(encoding="utf-8")
    assert load_run(directory) == run
    frozen = freeze(directory, tmp_path / "baselines", "unicode")
    assert load_run(frozen) == run


def test_a_run_is_immutable(run_factory, tmp_path: Path) -> None:
    run = run_factory(QUERIES)
    directory = _write(run, tmp_path)
    before = (directory / "items.jsonl").read_bytes()

    with pytest.raises(FileExistsError):
        _write(run, tmp_path)

    assert (directory / "items.jsonl").read_bytes() == before


def test_a_crash_while_writing_publishes_nothing(
    run_factory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = run_factory(QUERIES)
    real = storage._atomic_write
    calls: list[str] = []

    def crash_on_second(path: Path, data: bytes) -> None:
        calls.append(path.name)
        if len(calls) == 2:
            raise OSError("disk full")
        real(path, data)

    monkeypatch.setattr(storage, "_atomic_write", crash_on_second)
    with pytest.raises(OSError, match="disk full"):
        _write(run, tmp_path)
    monkeypatch.undo()

    final = run_directory(tmp_path, run.manifest)
    assert not final.exists()
    # the crash debris is cleaned up by the retry, which then succeeds
    assert load_run(_write(run, tmp_path)) == run


@pytest.mark.parametrize(
    "overrides",
    [
        {"run_id": "../escape"},
        {"run_id": "a/b"},
        {"run_id": ".hidden"},
        {"config_hash": "../../etc"},
        {"config_hash": "short"},
        {"dataset_name": "Bad_Name"},
    ],
)
def test_a_path_component_that_could_escape_is_refused(
    run_factory, tmp_path: Path, overrides: dict[str, str]
) -> None:
    run = run_factory(QUERIES, **overrides)

    with pytest.raises(ValueError, match="directory component"):
        _write(run, tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_a_summary_for_another_run_is_refused(run_factory, tmp_path: Path) -> None:
    run = run_factory(QUERIES)
    other = run_factory(QUERIES, run_id="run-b")

    with pytest.raises(ValueError, match="does not belong"):
        write_run(tmp_path, run.manifest, run.items, other.summary)


def test_repeated_query_ids_are_refused(run_factory, tmp_path: Path) -> None:
    run = run_factory(QUERIES)

    with pytest.raises(ValueError, match="repeat a query_id"):
        write_run(tmp_path, run.manifest, [*run.items, run.items[0]], run.summary)


def test_a_corrupt_artifact_fails_loading(run_factory, tmp_path: Path) -> None:
    directory = _write(run_factory(QUERIES), tmp_path)
    (directory / "items.jsonl").write_text("{not json\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_run(directory)


def test_freeze_writes_gzip_items_and_loads_back_equal(run_factory, tmp_path: Path) -> None:
    run = run_factory(QUERIES)
    directory = _write(run, tmp_path / "runs")

    frozen = freeze(directory, tmp_path / "baselines", "ci-tiny")

    assert sorted(p.name for p in frozen.iterdir()) == [
        "items.jsonl.gz",
        "manifest.json",
        "summary.json",
    ]
    assert (
        gzip.decompress((frozen / "items.jsonl.gz").read_bytes())
        == (directory / "items.jsonl").read_bytes()
    )
    assert load_run(frozen) == run


def test_freezing_is_reproducible_byte_for_byte(run_factory, tmp_path: Path) -> None:
    directory = _write(run_factory(QUERIES), tmp_path / "runs")

    first = freeze(directory, tmp_path / "baselines", "one")
    second = freeze(directory, tmp_path / "baselines", "two")

    for name in ("items.jsonl.gz", "manifest.json", "summary.json"):
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_freeze_never_overwrites_a_baseline(run_factory, tmp_path: Path) -> None:
    directory = _write(run_factory(QUERIES), tmp_path / "runs")
    freeze(directory, tmp_path / "baselines", "ci-tiny")

    with pytest.raises(FileExistsError):
        freeze(directory, tmp_path / "baselines", "ci-tiny")


@pytest.mark.parametrize("name", ["../x", "A", "", "a/b", ".x", "x" * 65])
def test_freeze_refuses_a_bad_baseline_name(run_factory, tmp_path: Path, name: str) -> None:
    directory = _write(run_factory(QUERIES), tmp_path / "runs")

    with pytest.raises(ValueError, match="baseline name"):
        freeze(directory, tmp_path / "baselines", name)


def test_freeze_refuses_a_directory_that_is_not_a_valid_run(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()

    with pytest.raises(FileNotFoundError):
        freeze(tmp_path / "empty", tmp_path / "baselines", "x")


# --- credentials ---------------------------------------------------------------------------------

SECRET_URL = "postgresql://u:SECRET@h/db_eval"


def test_no_artifact_holds_the_database_password(run_factory, tmp_path: Path) -> None:
    run = run_factory(QUERIES, database=redact_location(SECRET_URL))
    directory = _write(run, tmp_path / "runs")
    frozen = freeze(directory, tmp_path / "baselines", "ci-tiny")

    files = [p for root in (directory, frozen) for p in root.iterdir()]
    assert files
    for path in files:
        content = path.read_bytes()
        if path.suffix == ".gz":
            content = gzip.decompress(content)
        assert b"SECRET" not in content, path
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["environment"]["database"] == "h/db_eval"


def test_a_raw_url_cannot_become_a_manifest_environment() -> None:
    with pytest.raises(ValueError):
        EnvironmentInfo(
            backend="postgres",
            package_version="0",
            git_sha=None,
            git_dirty=None,
            python="3.12",
            platform="linux",
            database=SECRET_URL,
            embedding_endpoint=None,
        )


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("postgresql://u:SECRET@h/db_eval", "h/db_eval"),
        (
            "postgresql://u:SECRET@db.example:5433/rag_eval?sslmode=require&password=SECRET",
            "db.example:5433/rag_eval",
        ),
        ("postgresql+psycopg://user@Host:5432/x_eval", "host:5432/x_eval"),
        ("postgresql://localhost:5432/rag_eval", "localhost:5432/rag_eval"),
        ("  postgresql://u:p%40ss@h:1/d#frag ", "h:1/d"),
        ("postgresql://u:p@ss@h/d", "h/d"),
    ],
)
def test_redact_location_keeps_only_host_port_and_database(url: str, expected: str) -> None:
    result = redact_location(url)

    assert result == expected
    assert "SECRET" not in result and "@" not in result


@pytest.mark.parametrize(
    "url",
    [
        "",
        "h/db",
        "host=h dbname=d password=SECRET",
        "postgresql://u:SECRET@/db",
        "postgresql://u:SECRET@h",
        "postgresql://u:SECRET@h/",
        "postgresql://u:SECRET@h/a/b",
        "postgresql://u:SECRET@h:notaport/db",
        "postgresql://u:SECRET@[::1]/db",
        "postgresql://u:pa/ss@h/db",
    ],
)
def test_redact_location_refuses_what_it_cannot_reduce_and_never_echoes_it(url: str) -> None:
    with pytest.raises(ValueError) as caught:
        redact_location(url)

    assert "SECRET" not in str(caught.value) and "pa/ss" not in str(caught.value)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://key@gateway.local:4000/v1/embeddings?k=SECRET", "https://gateway.local:4000"),
        ("http://spark:8000", "http://spark:8000"),
        ("HTTPS://Host/", "https://host"),
    ],
)
def test_redact_endpoint_keeps_scheme_host_and_port(url: str, expected: str) -> None:
    assert redact_endpoint(url) == expected


@pytest.mark.parametrize("url", ["", "ftp://h", "h:4000", "https:///x", "https://u:SECRET@h:zz/"])
def test_redact_endpoint_refuses_non_http_urls(url: str) -> None:
    with pytest.raises(ValueError) as caught:
        redact_endpoint(url)

    assert "SECRET" not in str(caught.value)
