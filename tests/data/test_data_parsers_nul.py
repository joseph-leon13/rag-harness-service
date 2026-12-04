"""parse_bytes is the chokepoint for NUL in uploaded documents: nothing it returns contains one."""

import io

import pytest
from pypdf import PdfReader

from rag_harness_service.pipelines.ingestion.parsers import parse_bytes
from tests.fakes import pdf_with_text

NUL = "\x00"


def test_the_pdf_fixture_really_extracts_a_nul() -> None:
    pdf = pdf_with_text(b"BT /F1 12 Tf 72 700 Td (alpha\\000beta) Tj ET")

    assert PdfReader(io.BytesIO(pdf)).pages[0].extract_text() == "alpha\x00beta"


def test_pdf_text_with_embedded_nul_is_stripped() -> None:
    pdf = pdf_with_text(b"BT /F1 12 Tf 72 700 Td (alpha\\000beta\\000 gamma) Tj ET")

    parsed = parse_bytes(pdf, filename="doc.pdf", content_type=None)

    assert parsed.text == "alphabeta gamma"
    assert parsed.metadata == {"pages": "1"}


@pytest.mark.parametrize(
    ("name", "data", "expected"),
    [
        ("a.txt", b"hel\x00lo wor\x00ld", "hello world"),
        ("a.md", b"# ti\x00tle\n\x00body", "# title\nbody"),
        ("a.csv", b"a,b\n1\x00,2\x00\n", "a,b\n1,2\n"),
        ("a.txt", b"\xef\xbb\xbf\x00bom then nul", "bom then nul"),
        ("a.txt", b"\x00\x00\x00", ""),
    ],
)
def test_text_formats_strip_nul(name: str, data: bytes, expected: str) -> None:
    parsed = parse_bytes(data, filename=name, content_type=None)

    assert parsed.text == expected
    assert NUL not in parsed.text


def test_json_with_an_escaped_nul_never_yields_a_raw_nul() -> None:
    parsed = parse_bytes(b'{"k": "a\\u0000b"}', filename="a.json", content_type=None)

    assert NUL not in parsed.text


def test_source_name_and_metadata_are_stripped_too() -> None:
    parsed = parse_bytes(b"text", filename="dir/na\x00me.txt", content_type="text/pl\x00ain")

    assert parsed.source_name == "name.txt"
    assert parsed.metadata == {"declared_content_type": "text/plain"}


def test_a_clean_document_is_returned_unchanged() -> None:
    parsed = parse_bytes(b"plain \x01 text \xe2\x80\xa8 ok", filename="a.txt", content_type=None)

    assert parsed.text == "plain \x01 text   ok"
