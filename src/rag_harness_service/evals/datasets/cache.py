"""The eval dataset cache and downloader (slice E2).

This is the one non-Gateway network client in the package: it fetches the public BEIR archives
(tests/modelpathgate.py restricts `httpx` to the Gateway files and this one). It never sends a
credential, ignores proxy and netrc settings (`trust_env=False`), and treats the archive as
untrusted bytes: it checks the published md5, validates EVERY member before writing any of them,
and extracts into a new, empty directory. Nothing from an archive is ever imported or executed;
the loaders parse JSON and TSV only.

Layout under the cache directory: `datasets/<name>/<md5>.zip` (kept, so the sha256 can be
re-checked) and `datasets/<name>/<md5>/` (the extracted tree), whose `.complete` marker is written
last and records the md5, the sha256 and the sizes. A directory without the marker is a failed
extraction and is removed and redone."""

import hashlib
import json
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import httpx

from rag_harness_service.evals.datasets.model import DatasetSpec

CONNECT_TIMEOUT_SECONDS: Final = 10.0
READ_TIMEOUT_SECONDS: Final = 60.0
MAX_DOWNLOAD_BYTES: Final = 200 * 1024 * 1024
MAX_EXTRACTED_BYTES: Final = 2 * 1024**3
MAX_MEMBERS: Final = 50_000
COMPLETE_MARKER: Final = ".complete"
CHUNK_BYTES: Final = 1024 * 1024

_MODE_TYPE_MASK: Final = 0o170000
_MODE_REGULAR: Final = 0o100000
_MODE_DIRECTORY: Final = 0o040000

PROJECT_ROOT: Final = Path(__file__).resolve().parents[4]
FORBIDDEN_CACHE_PARENTS: Final = ("src", "tests")


type DownloadTransport = httpx.BaseTransport  # the injectable test seam


class DatasetCacheError(ValueError):
    """A refused cache path, a failed download or checksum, or an unsafe archive."""


@dataclass(frozen=True, slots=True)
class ArchiveReport:
    members: int
    extracted_bytes: int


def remove_tree(path: Path) -> None:
    """Delete a directory tree under the cache; symlinks are unlinked, never followed."""
    if not path.is_symlink() and path.is_dir():
        for child in path.iterdir():
            remove_tree(child)
        path.rmdir()
    else:
        path.unlink(missing_ok=True)


def default_cache_dir() -> Path:
    return PROJECT_ROOT / ".cache" / "rag-eval"


def resolve_cache_dir(cache_dir: Path | None = None, *, project_root: Path | None = None) -> Path:
    """Absolute cache directory; refuses anything under the project's `src/` or `tests/`."""
    root = (project_root or PROJECT_ROOT).resolve()
    resolved = (cache_dir if cache_dir is not None else root / ".cache" / "rag-eval").resolve()
    for forbidden in FORBIDDEN_CACHE_PARENTS:
        if resolved.is_relative_to(root / forbidden):
            raise DatasetCacheError(
                f"the cache directory must not be under {forbidden}/: {resolved}"
            )
    return resolved


def validate_member(info: zipfile.ZipInfo) -> str:
    """The safe relative name of a member, or a DatasetCacheError (never a path outside)."""
    name = info.filename
    if "\x00" in name:
        raise DatasetCacheError("archive member name contains NUL")
    normalized = name.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) > 1 and normalized[1] == ":"):
        raise DatasetCacheError(f"archive member has an absolute path: {name!r}")
    if ".." in normalized.split("/"):
        raise DatasetCacheError(f"archive member has a parent reference: {name!r}")
    kind = (info.external_attr >> 16) & _MODE_TYPE_MASK
    if kind not in (0, _MODE_REGULAR, _MODE_DIRECTORY):
        raise DatasetCacheError(f"archive member is a symlink or special file: {name!r}")
    return normalized


def extract_archive(archive: Path, destination: Path) -> ArchiveReport:
    """Validate every member, then extract into `destination` (new or empty). Any failure leaves
    no `destination` behind."""
    if destination.exists() and any(destination.iterdir()):
        raise DatasetCacheError(f"extraction directory is not empty: {destination}")
    try:
        return _extract(archive, destination)
    except (
        DatasetCacheError,
        zipfile.BadZipFile,
        OSError,
        RuntimeError,
        NotImplementedError,
        zlib.error,
    ) as error:
        remove_tree(destination)
        if isinstance(error, DatasetCacheError):
            raise
        raise DatasetCacheError(f"cannot extract {archive.name}: {error}") from error


def _extract(archive: Path, destination: Path) -> ArchiveReport:
    written = 0
    with zipfile.ZipFile(archive) as bundle:
        members = bundle.infolist()
        if len(members) > MAX_MEMBERS:
            raise DatasetCacheError(f"archive has {len(members)} members, over {MAX_MEMBERS}")
        names = [validate_member(info) for info in members]
        if sum(info.file_size for info in members) > MAX_EXTRACTED_BYTES:
            raise DatasetCacheError(f"archive expands past {MAX_EXTRACTED_BYTES} bytes")
        destination.mkdir(parents=True, exist_ok=True)
        base = destination.resolve()
        for info, name in zip(members, names, strict=True):
            target = (base / name).resolve()
            if not target.is_relative_to(base) or target == base:
                raise DatasetCacheError(f"archive member escapes the directory: {name!r}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(info) as source, target.open("xb") as sink:
                while chunk := source.read(CHUNK_BYTES):
                    written += len(chunk)
                    if written > MAX_EXTRACTED_BYTES:
                        raise DatasetCacheError("archive expanded past the size cap")
                    sink.write(chunk)
    return ArchiveReport(members=len(members), extracted_bytes=written)


def _require_https(request: httpx.Request) -> None:
    """Request hook, run before EVERY hop (the first request and each redirect)."""
    if request.url.scheme != "https":
        raise DatasetCacheError(f"refusing a non-https hop (redirect?): {request.url.scheme}://")


def download_archive(
    url: str, destination: Path, *, transport: DownloadTransport | None = None
) -> tuple[str, str, int]:
    """Stream `url` to `destination`; returns (md5, sha256, size). Refuses non-https (also any
    redirect hop), oversize."""
    if not url.startswith("https://"):
        raise DatasetCacheError(f"dataset URLs must be https: {url}")
    md5, sha256, size = hashlib.md5(usedforsecurity=False), hashlib.sha256(), 0
    timeout = httpx.Timeout(READ_TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS)
    try:
        with httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            trust_env=False,
            transport=transport,
            event_hooks={"request": [_require_https]},
        ) as client:
            with client.stream("GET", url) as response:
                if response.status_code != 200:
                    raise DatasetCacheError(f"{url} answered {response.status_code}")
                declared = response.headers.get("content-length", "")
                if declared.isdigit() and int(declared) > MAX_DOWNLOAD_BYTES:
                    raise DatasetCacheError(f"{url} is {declared} bytes, over the cap")
                with destination.open("wb") as sink:
                    for chunk in response.iter_bytes(CHUNK_BYTES):
                        size += len(chunk)
                        if size > MAX_DOWNLOAD_BYTES:
                            raise DatasetCacheError(f"{url} is over {MAX_DOWNLOAD_BYTES} bytes")
                        md5.update(chunk)
                        sha256.update(chunk)
                        sink.write(chunk)
    except httpx.HTTPError as error:
        raise DatasetCacheError(f"download of {url} failed: {error}") from error
    return md5.hexdigest(), sha256.hexdigest(), size


def ensure_dataset(
    spec: DatasetSpec,
    *,
    cache_dir: Path | None = None,
    transport: DownloadTransport | None = None,
) -> Path:
    """The extracted directory of a downloadable dataset, fetching it when it is not cached."""
    if spec.source_url is None or spec.md5 is None:
        raise DatasetCacheError(f"dataset {spec.name} has no download (source_url and md5)")
    base = resolve_cache_dir(cache_dir) / "datasets" / spec.name
    extracted = base / spec.md5
    if (extracted / COMPLETE_MARKER).is_file():
        return extracted
    base.mkdir(parents=True, exist_ok=True)
    archive, partial = base / f"{spec.md5}.zip", base / f"{spec.md5}.zip.part"
    try:
        md5, sha256, size = download_archive(spec.source_url, partial, transport=transport)
        if md5 != spec.md5.lower():
            raise DatasetCacheError(
                f"md5 mismatch for {spec.name}: expected {spec.md5}, downloaded {md5}"
            )
        partial.replace(archive)
    finally:
        partial.unlink(missing_ok=True)
    if extracted.exists():
        remove_tree(extracted)  # a failed earlier extraction: never extract into old content
    try:
        report = extract_archive(archive, extracted)
    except DatasetCacheError:
        remove_tree(extracted)
        raise
    marker = {"md5": md5, "sha256": sha256, "bytes": size, "members": report.members}
    (extracted / COMPLETE_MARKER).write_text(json.dumps(marker), encoding="utf-8")
    return extracted


def cached_dataset(spec: DatasetSpec, *, cache_dir: Path | None = None) -> Path | None:
    """The extracted directory when the dataset is already cached, else None (no network)."""
    if spec.md5 is None:
        return None
    extracted = resolve_cache_dir(cache_dir) / "datasets" / spec.name / spec.md5
    return extracted if (extracted / COMPLETE_MARKER).is_file() else None
