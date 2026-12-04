"""Parsers (blocking, from bytes) and chunking."""

import io

import pytest
from pypdf import PdfWriter

from rag_harness_service.core.exceptions import (
    ConfigurationError,
    IngestionError,
    ParserUnavailableError,
    UnsupportedMediaTypeError,
)
from rag_harness_service.pipelines.ingestion.chunking import chunk_text
from rag_harness_service.pipelines.ingestion.parsers import ReductoParser, parse_bytes
from tests.fakes import make_settings


def blank_pdf(pages: int = 2) -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=72, height=72)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("filename", "media_type"),
    [("a.txt", "text/plain"), ("a.md", "text/markdown"), ("A.TXT", "text/plain")],
)
def test_text_formats_decode(filename, media_type):
    parsed = parse_bytes("héllo".encode(), filename=filename, content_type=None)

    assert parsed.text == "héllo"
    assert parsed.media_type == media_type
    assert parsed.source_name == filename


def test_utf8_bom_is_stripped():
    assert parse_bytes(b"\xef\xbb\xbfhi", filename="a.txt", content_type=None).text == "hi"


def test_csv_text_is_kept_verbatim():
    parsed = parse_bytes(b"a,b\n1,2\n", filename="t.csv", content_type="text/csv")

    assert parsed.text == "a,b\n1,2\n"
    assert parsed.media_type == "text/csv"
    assert parsed.metadata["declared_content_type"] == "text/csv"


def test_json_is_normalised_and_invalid_json_fails():
    parsed = parse_bytes(b'{"k":["v"]}', filename="d.json", content_type=None)

    assert '"k"' in parsed.text and "\n" in parsed.text
    with pytest.raises(IngestionError, match="invalid JSON"):
        parse_bytes(b"{nope", filename="d.json", content_type=None)


def test_pdf_pages_counted_from_bytes_with_no_temp_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    parsed = parse_bytes(blank_pdf(2), filename="doc.pdf", content_type=None)

    assert parsed.metadata["pages"] == "2"
    assert parsed.media_type == "application/pdf"
    assert list(tmp_path.iterdir()) == []


def test_corrupt_pdf_fails_as_ingestion_error():
    with pytest.raises(IngestionError):
        parse_bytes(b"%PDF-1.4 not really", filename="doc.pdf", content_type=None)


def test_non_utf8_text_fails_as_ingestion_error():
    with pytest.raises(IngestionError, match="UTF-8"):
        parse_bytes(b"\xff\xfe\x00bad", filename="a.txt", content_type=None)


@pytest.mark.parametrize("filename", ["a.exe", "noext", "a.txt.sh", "a.", ".txt.bak", "a.docx"])
def test_suffix_outside_allowlist_is_rejected(filename):
    with pytest.raises(UnsupportedMediaTypeError):
        parse_bytes(b"x", filename=filename, content_type=None)


def test_declared_content_type_never_overrides_the_suffix_allowlist():
    with pytest.raises(UnsupportedMediaTypeError):
        parse_bytes(b"x", filename="a.exe", content_type="text/plain")


def test_path_components_are_stripped_from_source_name():
    parsed = parse_bytes(b"x", filename="../../etc/dir\\evil.txt", content_type=None)

    assert parsed.source_name == "evil.txt"


def test_reducto_is_blocked_on_govcloud():
    settings = make_settings(aws_partition="aws-us-gov")

    with pytest.raises(ParserUnavailableError):
        ReductoParser(settings).parse(b"x", filename="a.pdf")


def test_reducto_unconfigured_is_a_configuration_error():
    with pytest.raises(ConfigurationError):
        ReductoParser(make_settings()).parse(b"x", filename="a.pdf")


def test_reducto_configured_is_still_a_stub():
    settings = make_settings(enable_reducto=True, reducto_api_key="k")

    with pytest.raises(ParserUnavailableError, match="not implemented"):
        ReductoParser(settings).parse(b"x", filename="a.pdf")


def test_chunks_respect_size_and_cover_the_text():
    text = " ".join(f"word{i}" for i in range(400))

    chunks = chunk_text(text, chunk_size=200, chunk_overlap=20)

    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    assert all(f"word{i}" in " ".join(chunks) for i in (0, 199, 399))


def test_chunk_overlap_repeats_text_between_neighbours():
    text = " ".join(f"w{i:03d}" for i in range(200))

    chunks = chunk_text(text, chunk_size=100, chunk_overlap=30)

    assert chunks[0].split()[-1] in chunks[1].split()


def test_blank_and_empty_text_yield_no_chunks():
    assert chunk_text("", chunk_size=100, chunk_overlap=10) == []
    assert chunk_text(" \n\n  ", chunk_size=100, chunk_overlap=10) == []


@pytest.mark.parametrize("size_overlap", [(100, 100), (100, 150), (0, 0), (100, -1)])
def test_invalid_chunk_geometry_is_refused(size_overlap):
    size, overlap = size_overlap

    with pytest.raises(ConfigurationError):
        chunk_text("text", chunk_size=size, chunk_overlap=overlap)
