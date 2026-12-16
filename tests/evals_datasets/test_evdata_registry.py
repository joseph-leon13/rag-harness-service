"""Registry pins (URLs, md5s, licenses are the spec's facts) and the end-to-end load path through
the cache with a mocked transport. The `beir` tests need real cached data and are skipped."""

import hashlib
import zipfile
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from rag_harness_service.evals.datasets import DATASETS, get_spec, load_dataset
from rag_harness_service.evals.datasets.beir import BeirLoader
from rag_harness_service.evals.datasets.cache import cached_dataset
from rag_harness_service.evals.datasets.model import DATASET_NAME_RE
from rag_harness_service.evals.datasets.registry import resolve_root

NOT_REPORTED = "not reported by the BEIR authors"
BEIR_PIN = {
    "scifact": ("5f7d1de60b170fc8027bb7898e2efca1", "CC BY-NC 2.0", "train"),
    "nfcorpus": ("a89dba18a62ef92f7d323ec890a0d38d", NOT_REPORTED, "dev"),
    "fiqa": ("17918ed23cd04fb15047f73e6c3bd9d9", NOT_REPORTED, "dev"),
}


def test_the_registry_lists_exactly_the_five_datasets() -> None:
    assert sorted(DATASETS) == ["fiqa", "nfcorpus", "scifact", "synthetic-tech", "tiny"]
    assert all(DATASET_NAME_RE.fullmatch(name) for name in DATASETS)
    assert all(spec.name == name for name, spec in DATASETS.items())
    assert all(spec.decision_split == "test" for spec in DATASETS.values())
    assert all(spec.decision_split in spec.splits for spec in DATASETS.values())


@pytest.mark.parametrize("name", sorted(BEIR_PIN))
def test_beir_specs_pin_url_md5_license_and_tuning_split(name: str) -> None:
    md5, license_text, tuning = BEIR_PIN[name]
    spec = get_spec(name)
    assert spec.kind == "beir"
    assert spec.source_url == (
        f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
    )
    assert (spec.md5, spec.license, spec.tuning_split) == (md5, license_text, tuning)
    assert spec.default_profile == "default"


def test_synthetic_and_fixture_specs_have_no_download() -> None:
    synthetic, tiny = get_spec("synthetic-tech"), get_spec("tiny")
    assert (synthetic.kind, synthetic.default_profile) == ("synthetic", "tech_docs")
    assert tiny.kind == "fixture"
    for spec in (synthetic, tiny):
        assert spec.source_url is None and spec.md5 is None
        assert spec.tuning_split == "tune" and spec.splits == ("tune", "test")


def test_an_unknown_dataset_names_the_known_ones() -> None:
    with pytest.raises(ValueError, match="unknown dataset 'nope'.*scifact"):
        get_spec("nope")


def test_an_uncached_beir_dataset_is_not_fetched_unless_asked(tmp_path: Path) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no network without download=True")

    with pytest.raises(FileNotFoundError, match="not cached"):
        load_dataset("scifact", cache_dir=tmp_path, transport=httpx.MockTransport(refuse))


def make_scifact_zip(path: Path) -> bytes:
    header = "query-id\tcorpus-id\tscore\n"
    with zipfile.ZipFile(path, "w") as bundle:
        bundle.writestr("scifact/corpus.jsonl", '{"_id": "d1", "title": "T", "text": "body"}\n')
        bundle.writestr("scifact/queries.jsonl", '{"_id": "q1", "text": "what"}\n')
        bundle.writestr("scifact/qrels/test.tsv", header + "q1\td1\t1\n")
        bundle.writestr("scifact/qrels/train.tsv", header + "q1\td1\t1\n")
    return path.read_bytes()


def test_download_then_load_through_the_cache_with_a_mocked_transport(tmp_path: Path) -> None:
    payload = make_scifact_zip(tmp_path / "scifact.zip")
    md5 = hashlib.md5(payload, usedforsecurity=False).hexdigest()
    spec = replace(get_spec("scifact"), md5=md5)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, content=payload)

    transport = httpx.MockTransport(handler)
    root = resolve_root(spec, cache_dir=tmp_path / "cache", download=True, transport=transport)
    assert root.name == "scifact" and (root / "corpus.jsonl").is_file()
    assert calls == [spec.source_url]
    assert cached_dataset(spec, cache_dir=tmp_path / "cache") is not None

    loaded = BeirLoader().load(spec, split="test", root=root)
    assert [d.text for d in loaded.corpus] == ["T\n\nbody"]
    assert [q.query_id for q in loaded.queries] == ["q1"]


# ---- real data: `pytest -m beir` once the datasets are cached (the tests never download) ----

REAL_COUNTS = {"scifact": (300, 5183), "nfcorpus": (323, 3633), "fiqa": (648, 57638)}


@pytest.mark.beir
@pytest.mark.parametrize("name", sorted(REAL_COUNTS))
def test_the_real_test_split_has_the_published_sizes(name: str) -> None:
    if cached_dataset(get_spec(name)) is None:
        pytest.skip(f"{name} is not in the eval cache")
    loaded = load_dataset(name)
    assert (len(loaded.queries), len(loaded.corpus)) == REAL_COUNTS[name]
