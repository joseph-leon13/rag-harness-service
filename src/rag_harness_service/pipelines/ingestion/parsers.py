"""Local document parsers. parse_bytes is synchronous and blocking: callers use to_thread."""

import io
import json
import posixpath
from dataclasses import dataclass, field
from typing import Final

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from rag_harness_service.core.config import AwsPartition, Settings
from rag_harness_service.core.exceptions import (
    ConfigurationError,
    IngestionError,
    ParserUnavailableError,
    UnsupportedMediaTypeError,
)

ALLOWED_SUFFIXES: Final = frozenset({".txt", ".md", ".csv", ".json", ".pdf"})


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    text: str
    source_name: str
    media_type: str
    metadata: dict[str, str] = field(default_factory=dict)


def file_suffix(filename: str) -> str:
    return posixpath.splitext(filename.replace("\\", "/"))[1].lower()


def check_suffix(filename: str) -> str:
    """Return the lower-case suffix, or raise UnsupportedMediaTypeError."""
    suffix = file_suffix(filename)
    if suffix not in ALLOWED_SUFFIXES:
        raise UnsupportedMediaTypeError(
            "unsupported file type", details={"suffix": suffix, "allowed": sorted(ALLOWED_SUFFIXES)}
        )
    return suffix


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise IngestionError("file is not valid UTF-8 text") from exc


def _parse_pdf(data: bytes) -> tuple[str, dict[str, str]]:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise IngestionError("encrypted PDFs are not supported")
        pages = [page.extract_text() or "" for page in reader.pages]
    except PyPdfError as exc:
        raise IngestionError(f"unreadable PDF: {exc}") from exc
    return "\n\n".join(pages), {"pages": str(len(pages))}


def parse_bytes(data: bytes, *, filename: str, content_type: str | None) -> ParsedDocument:
    """Parse from memory (no temp files). The caller supplies the display filename only; its
    suffix selects the parser, and content_type is recorded, never trusted for dispatch."""
    suffix = check_suffix(filename)
    metadata: dict[str, str] = {}
    if suffix == ".pdf":
        text, metadata = _parse_pdf(data)
        media_type = "application/pdf"
    elif suffix == ".json":
        try:
            text = json.dumps(json.loads(_decode(data)), indent=2, ensure_ascii=False)
        except json.JSONDecodeError as exc:
            raise IngestionError(f"invalid JSON: {exc.msg}") from exc
        media_type = "application/json"
    elif suffix == ".csv":
        text, media_type = _decode(data), "text/csv"
    else:
        text, media_type = _decode(data), "text/markdown" if suffix == ".md" else "text/plain"
    if content_type:
        metadata["declared_content_type"] = content_type
    return ParsedDocument(
        text=text,
        source_name=posixpath.basename(filename.replace("\\", "/")),
        media_type=media_type,
        metadata=metadata,
    )


class ReductoParser:
    """Stub. Never usable on aws-us-gov; unconfigured use is a ConfigurationError."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def parse(self, data: bytes, *, filename: str) -> ParsedDocument:
        if self._settings.aws_partition is AwsPartition.GOVCLOUD:
            raise ParserUnavailableError("Reducto is blocked on aws-us-gov")
        if not self._settings.enable_reducto or self._settings.reducto_api_key is None:
            raise ConfigurationError("Reducto is not configured (ENABLE_REDUCTO, REDUCTO_API_KEY)")
        raise ParserUnavailableError("Reducto parsing is not implemented in phase 1")
