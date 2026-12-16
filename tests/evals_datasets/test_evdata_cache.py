"""Cache and downloader: hostile archives are refused, checksums are verified, nothing touches the
network (httpx.MockTransport) and nothing is written outside the cache directory."""

import hashlib
import json
import zipfile
import zlib
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from rag_harness_service.evals.datasets import cache
from rag_harness_service.evals.datasets.cache import (
    DatasetCacheError,
    default_cache_dir,
    ensure_dataset,
    extract_archive,
    resolve_cache_dir,
)
from rag_harness_service.evals.datasets.model import DatasetSpec

URL = "https://example.test/datasets/toy.zip"


def build_zip(path: Path, members: dict[str, bytes | tuple[str, int]]) -> bytes:
    """members: name -> bytes, or (name, unix mode) pairs for an entry with explicit mode bits."""
    with zipfile.ZipFile(path, "w") as bundle:
        for name, content in members.items():
            info = zipfile.ZipInfo(name)
            if isinstance(content, tuple):
                info.external_attr = content[1] << 16
                bundle.writestr(info, content[0])
            else:
                bundle.writestr(info, content)
    return path.read_bytes()


def symlink_member(name: str, target: str) -> dict[str, tuple[str, int]]:
    return {name: (target, 0o120777)}


def spec_for(payload: bytes, *, md5: str | None = None) -> DatasetSpec:
    return DatasetSpec(
        name="toy",
        version="1",
        kind="beir",
        source_url=URL,
        md5=md5 or hashlib.md5(payload, usedforsecurity=False).hexdigest(),
        license="test",
        default_profile="default",
        splits=("test",),
        decision_split="test",
        tuning_split=None,
    )


def serving(payload: bytes, status: int = 200, headers: dict[str, str] | None = None):
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(status, content=payload, headers=headers)

    return httpx.MockTransport(handler), calls


def test_zip_slip_member_is_refused_and_nothing_is_written(tmp_path: Path) -> None:
    archive = tmp_path / "evil.zip"
    build_zip(archive, {"ok/first.txt": b"x", "../escaped.txt": b"pwn"})
    destination = tmp_path / "out" / "dest"
    with pytest.raises(DatasetCacheError, match=r"parent reference"):
        extract_archive(archive, destination)
    assert not (tmp_path / "out" / "escaped.txt").exists()
    assert not destination.exists(), "every member is validated before any is written"


def test_nested_parent_reference_and_backslash_forms_are_refused(tmp_path: Path) -> None:
    for name in ("a/../../b.txt", "a\\..\\..\\b.txt"):
        archive = tmp_path / "evil.zip"
        build_zip(archive, {name: b"x"})
        with pytest.raises(DatasetCacheError, match="parent reference"):
            extract_archive(archive, tmp_path / "dest")


@pytest.mark.parametrize("name", ["/etc/passwd", "C:/windows/x", "\\abs\\x"])
def test_absolute_member_is_refused(tmp_path: Path, name: str) -> None:
    archive = tmp_path / "abs.zip"
    build_zip(archive, {name: b"x"})
    with pytest.raises(DatasetCacheError, match="absolute"):
        extract_archive(archive, tmp_path / "dest")


def test_symlink_member_is_refused(tmp_path: Path) -> None:
    archive = tmp_path / "link.zip"
    build_zip(archive, {"ok.txt": b"x", **symlink_member("link", "/etc/passwd")})
    with pytest.raises(DatasetCacheError, match="symlink"):
        extract_archive(archive, tmp_path / "dest")
    assert not (tmp_path / "dest").exists()


def test_special_file_member_is_refused(tmp_path: Path) -> None:
    archive = tmp_path / "fifo.zip"
    build_zip(archive, {"pipe": ("", 0o010644)})
    with pytest.raises(DatasetCacheError, match="symlink or special"):
        extract_archive(archive, tmp_path / "dest")


def test_too_many_members_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cache, "MAX_MEMBERS", 2)
    archive = tmp_path / "many.zip"
    build_zip(archive, {"a": b"1", "b": b"2", "c": b"3"})
    with pytest.raises(DatasetCacheError, match="members"):
        extract_archive(archive, tmp_path / "dest")


def test_oversize_archive_is_refused_by_declared_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cache, "MAX_EXTRACTED_BYTES", 10)
    archive = tmp_path / "big.zip"
    build_zip(archive, {"a": b"x" * 11})
    with pytest.raises(DatasetCacheError, match="expands past"):
        extract_archive(archive, tmp_path / "dest")
    assert not (tmp_path / "dest").exists()


def test_a_non_empty_destination_is_refused(tmp_path: Path) -> None:
    archive = tmp_path / "ok.zip"
    build_zip(archive, {"a.txt": b"1"})
    destination = tmp_path / "dest"
    destination.mkdir()
    (destination / "old.txt").write_text("old")
    with pytest.raises(DatasetCacheError, match="not empty"):
        extract_archive(archive, destination)


def test_a_corrupt_archive_is_a_cache_error(tmp_path: Path) -> None:
    archive = tmp_path / "bad.zip"
    archive.write_bytes(b"this is not a zip")
    with pytest.raises(DatasetCacheError, match="cannot extract"):
        extract_archive(archive, tmp_path / "dest")


def test_a_clean_archive_extracts_with_its_directories(tmp_path: Path) -> None:
    archive = tmp_path / "ok.zip"
    build_zip(archive, {"toy/": b"", "toy/corpus.jsonl": b"{}", "toy/qrels/test.tsv": b"h"})
    report = extract_archive(archive, tmp_path / "dest")
    assert report.members == 3
    assert (tmp_path / "dest" / "toy" / "qrels" / "test.tsv").read_bytes() == b"h"


def test_download_extracts_records_the_sha256_and_writes_the_marker_last(tmp_path: Path) -> None:
    archive = tmp_path / "toy.zip"
    payload = build_zip(archive, {"toy/corpus.jsonl": b"{}"})
    transport, calls = serving(payload)
    spec = spec_for(payload)

    extracted = ensure_dataset(spec, cache_dir=tmp_path / "cache", transport=transport)

    assert extracted == (tmp_path / "cache").resolve() / "datasets" / "toy" / spec.md5
    marker = json.loads((extracted / ".complete").read_text())
    assert marker["md5"] == spec.md5
    assert marker["sha256"] == hashlib.sha256(payload).hexdigest()
    assert (extracted / "toy" / "corpus.jsonl").read_bytes() == b"{}"
    assert len(calls) == 1
    assert not list(extracted.parent.glob("*.part"))


def test_a_cached_dataset_is_not_downloaded_again(tmp_path: Path) -> None:
    archive = tmp_path / "toy.zip"
    payload = build_zip(archive, {"toy/corpus.jsonl": b"{}"})
    transport, calls = serving(payload)
    spec = spec_for(payload)
    first = ensure_dataset(spec, cache_dir=tmp_path / "cache", transport=transport)
    second = ensure_dataset(spec, cache_dir=tmp_path / "cache", transport=transport)
    assert first == second
    assert len(calls) == 1
    assert cache.cached_dataset(spec, cache_dir=tmp_path / "cache") == first


def test_md5_mismatch_is_refused_and_leaves_no_files(tmp_path: Path) -> None:
    archive = tmp_path / "toy.zip"
    payload = build_zip(archive, {"toy/corpus.jsonl": b"{}"})
    transport, _ = serving(payload)
    spec = spec_for(payload, md5="0" * 32)
    with pytest.raises(DatasetCacheError, match="md5 mismatch"):
        ensure_dataset(spec, cache_dir=tmp_path / "cache", transport=transport)
    leftovers = [p for p in (tmp_path / "cache").rglob("*") if p.is_file()]
    assert leftovers == []
    assert cache.cached_dataset(spec, cache_dir=tmp_path / "cache") is None


def test_a_hostile_archive_with_the_right_md5_still_fails_and_is_not_marked_complete(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "evil.zip"
    payload = build_zip(archive, {"../escaped.txt": b"pwn"})
    transport, _ = serving(payload)
    spec = spec_for(payload)
    with pytest.raises(DatasetCacheError, match="parent reference"):
        ensure_dataset(spec, cache_dir=tmp_path / "cache", transport=transport)
    assert cache.cached_dataset(spec, cache_dir=tmp_path / "cache") is None
    assert not (tmp_path / "cache" / "escaped.txt").exists()


def test_a_failed_extraction_directory_is_redone(tmp_path: Path) -> None:
    archive = tmp_path / "toy.zip"
    payload = build_zip(archive, {"toy/corpus.jsonl": b"{}"})
    transport, _ = serving(payload)
    spec = spec_for(payload)
    stale = tmp_path / "cache" / "datasets" / "toy" / spec.md5
    stale.mkdir(parents=True)
    (stale / "half.txt").write_text("left by a crash, no marker")
    extracted = ensure_dataset(spec, cache_dir=tmp_path / "cache", transport=transport)
    assert not (extracted / "half.txt").exists()
    assert (extracted / ".complete").is_file()


def test_oversize_download_is_refused_by_the_stream_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cache, "MAX_DOWNLOAD_BYTES", 5)
    # an iterator body is chunked: no content-length, so only the running count can refuse it
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, content=iter([b"xxx"] * 40))
    )
    with pytest.raises(DatasetCacheError, match="over 5 bytes"):
        ensure_dataset(spec_for(b"x" * 100), cache_dir=tmp_path / "cache", transport=transport)
    assert [p for p in (tmp_path / "cache").rglob("*") if p.is_file()] == []


def test_oversize_download_is_refused_by_content_length(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cache, "MAX_DOWNLOAD_BYTES", 5)
    transport, _ = serving(b"x", headers={"content-length": "100"})
    # MockTransport recomputes nothing: the declared header is what the guard reads.
    with pytest.raises(DatasetCacheError, match="over the cap|over 5 bytes"):
        ensure_dataset(spec_for(b"x"), cache_dir=tmp_path / "cache", transport=transport)


def test_a_non_200_answer_is_refused(tmp_path: Path) -> None:
    transport, _ = serving(b"nope", status=404)
    with pytest.raises(DatasetCacheError, match="404"):
        ensure_dataset(spec_for(b"x"), cache_dir=tmp_path / "cache", transport=transport)


def test_a_network_failure_is_a_cache_error(tmp_path: Path) -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    with pytest.raises(DatasetCacheError, match="failed"):
        ensure_dataset(
            spec_for(b"x"), cache_dir=tmp_path / "cache", transport=httpx.MockTransport(boom)
        )


def test_redirects_are_followed(tmp_path: Path) -> None:
    archive = tmp_path / "toy.zip"
    payload = build_zip(archive, {"toy/corpus.jsonl": b"{}"})

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("toy.zip"):
            return httpx.Response(302, headers={"location": "https://mirror.test/blob"})
        return httpx.Response(200, content=payload)

    extracted = ensure_dataset(
        spec_for(payload), cache_dir=tmp_path / "cache", transport=httpx.MockTransport(handler)
    )
    assert (extracted / ".complete").is_file()


def test_a_redirect_to_plain_http_is_refused_before_the_request_is_sent(tmp_path: Path) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(302, headers={"location": "http://mirror.test/blob"})

    with pytest.raises(DatasetCacheError, match="non-https"):
        ensure_dataset(
            spec_for(b"x"), cache_dir=tmp_path / "cache", transport=httpx.MockTransport(handler)
        )

    assert seen == [URL]  # the http hop was never sent
    assert not list((tmp_path / "cache").rglob("*.zip"))


def test_a_later_http_hop_in_a_redirect_chain_is_refused(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "example.test":
            return httpx.Response(302, headers={"location": "https://mirror.test/a"})
        return httpx.Response(302, headers={"location": "http://evil.test/b"})

    with pytest.raises(DatasetCacheError, match="non-https"):
        ensure_dataset(
            spec_for(b"x"), cache_dir=tmp_path / "cache", transport=httpx.MockTransport(handler)
        )


@pytest.mark.parametrize(
    "error",
    [RuntimeError("encrypted"), NotImplementedError("compression type 99"), zlib.error("bad")],
)
def test_extraction_errors_from_the_zip_reader_are_cache_errors_and_leave_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    archive = tmp_path / "ok.zip"
    build_zip(archive, {"a.txt": b"1", "b/c.txt": b"2"})

    def broken(self: zipfile.ZipFile, *args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr(zipfile.ZipFile, "open", broken)
    destination = tmp_path / "dest"

    with pytest.raises(DatasetCacheError, match="cannot extract"):
        extract_archive(archive, destination)

    assert not destination.exists()


def test_an_encrypted_member_is_a_cache_error_and_leaves_nothing(tmp_path: Path) -> None:
    archive = tmp_path / "enc.zip"
    build_zip(archive, {"a.txt": b"1"})
    raw = bytearray(archive.read_bytes())
    # set the encryption flag (bit 0) in the local header and the central directory entry
    for signature, offset in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
        raw[raw.index(signature) + offset] |= 1
    archive.write_bytes(bytes(raw))
    destination = tmp_path / "dest"

    with pytest.raises(DatasetCacheError, match="cannot extract"):
        extract_archive(archive, destination)

    assert not destination.exists()


def test_the_client_has_the_specified_timeouts_and_ignores_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}
    real_client = httpx.Client

    def spy(**kwargs: object) -> httpx.Client:
        seen.update(kwargs)
        return real_client(**kwargs)

    monkeypatch.setattr(cache.httpx, "Client", spy)
    archive = tmp_path / "toy.zip"
    payload = build_zip(archive, {"toy/a": b"1"})
    transport, _ = serving(payload)
    ensure_dataset(spec_for(payload), cache_dir=tmp_path / "cache", transport=transport)
    timeout = seen["timeout"]
    assert isinstance(timeout, httpx.Timeout)
    assert (timeout.connect, timeout.read) == (10.0, 60.0)
    assert seen["follow_redirects"] is True
    assert seen["trust_env"] is False
    assert cache.MAX_DOWNLOAD_BYTES == 200 * 1024 * 1024


def test_a_plain_http_url_is_refused(tmp_path: Path) -> None:
    payload = b"x"
    spec = replace(spec_for(payload), source_url="http://example.test/toy.zip")
    transport, calls = serving(payload)
    with pytest.raises(DatasetCacheError, match="https"):
        ensure_dataset(spec, cache_dir=tmp_path / "cache", transport=transport)
    assert calls == []


def test_a_dataset_without_a_download_is_refused(tmp_path: Path) -> None:
    spec = replace(spec_for(b"x"), source_url=None, md5=None)
    with pytest.raises(DatasetCacheError, match="no download"):
        ensure_dataset(spec, cache_dir=tmp_path / "cache")
    assert cache.cached_dataset(spec, cache_dir=tmp_path / "cache") is None


def test_the_default_cache_dir_is_under_the_project_and_absolute() -> None:
    default = default_cache_dir()
    assert default.is_absolute()
    assert default.parts[-2:] == (".cache", "rag-eval")
    assert resolve_cache_dir() == default.resolve()


@pytest.mark.parametrize("inside", ["src", "tests", "src/pkg/deep", "tests/../src/x"])
def test_the_cache_dir_under_src_or_tests_is_refused(tmp_path: Path, inside: str) -> None:
    root = tmp_path / "project"
    with pytest.raises(DatasetCacheError, match=r"must not be under"):
        resolve_cache_dir(root / inside, project_root=root)


def test_a_relative_cache_dir_resolves_to_an_absolute_path(tmp_path: Path) -> None:
    resolved = resolve_cache_dir(tmp_path / "a" / ".." / "b", project_root=tmp_path / "project")
    assert resolved == (tmp_path / "b").resolve()


def test_a_symlink_into_src_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "project"
    (root / "src").mkdir(parents=True)
    link = tmp_path / "innocent"
    link.symlink_to(root / "src")
    with pytest.raises(DatasetCacheError, match="must not be under"):
        resolve_cache_dir(link, project_root=root)
