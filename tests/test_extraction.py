import fitz
import pytest

from app.core.exceptions import (
    EmptyDocumentError,
    PDFExtractionError,
    TextDecodingError,
    UnsupportedFileTypeError,
)
from app.services.extraction import extract_text


def make_pdf(pages: list[str], password: str | None = None) -> bytes:
    """Build a small PDF in memory. An empty string gives a blank page."""
    document = fitz.open()
    for text in pages:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text)
    if password:
        data = document.tobytes(
            encryption=fitz.PDF_ENCRYPT_AES_256, user_pw=password, owner_pw=password
        )
    else:
        data = document.tobytes()
    document.close()
    return data


# ---------- Valid files ----------


def test_valid_pdf_keeps_page_numbers() -> None:
    result = extract_text("report.pdf", make_pdf(["Hello from page one", "Second page text"]))
    assert result.file_type == "pdf"
    assert [page.page_number for page in result.pages] == [1, 2]
    assert "Hello from page one" in result.pages[0].text
    assert "Second page text" in result.pages[1].text


def test_blank_pdf_pages_are_skipped() -> None:
    result = extract_text("gaps.pdf", make_pdf(["", "Only the second page has text"]))
    assert [page.page_number for page in result.pages] == [2]


def test_valid_txt() -> None:
    result = extract_text("notes.txt", b"Hello world")
    assert result.file_type == "txt"
    assert len(result.pages) == 1
    assert result.pages[0].page_number is None
    assert result.full_text == "Hello world"


def test_txt_line_endings_are_normalised() -> None:
    result = extract_text("notes.txt", b"line one\r\nline two\rline three")
    assert result.full_text == "line one\nline two\nline three"


def test_utf16_txt_is_decoded() -> None:
    result = extract_text("windows.txt", "héllo wörld".encode("utf-16"))
    assert result.full_text == "héllo wörld"


def test_extension_is_case_insensitive() -> None:
    assert extract_text("NOTES.TXT", b"hello").file_type == "txt"
    assert extract_text("REPORT.PDF", make_pdf(["hello"])).file_type == "pdf"


def test_filename_directories_are_removed() -> None:
    assert extract_text("../../etc/passwd.txt", b"hello").filename == "passwd.txt"
    assert extract_text("C:\\Users\\me\\cv.txt", b"hello").filename == "cv.txt"


# ---------- Invalid files ----------


@pytest.mark.parametrize("filename", ["notes.docx", "image.png", "no_extension"])
def test_unsupported_extension(filename: str) -> None:
    with pytest.raises(UnsupportedFileTypeError):
        extract_text(filename, b"some content")


@pytest.mark.parametrize("content", [b"", b"   \n\n\t "])
def test_empty_txt(content: bytes) -> None:
    with pytest.raises(EmptyDocumentError):
        extract_text("empty.txt", content)


def test_pdf_without_extractable_text() -> None:
    with pytest.raises(EmptyDocumentError, match="no extractable text"):
        extract_text("scan.pdf", make_pdf(["", ""]))


@pytest.mark.parametrize("content", [b"this is not a pdf at all", b"%PDF-1.4 truncated garbage"])
def test_malformed_pdf(content: bytes) -> None:
    with pytest.raises(PDFExtractionError):
        extract_text("broken.pdf", content)


def test_password_protected_pdf() -> None:
    with pytest.raises(PDFExtractionError, match="password"):
        extract_text("secret.pdf", make_pdf(["secret text"], password="s3cret"))


def test_undecodable_txt() -> None:
    with pytest.raises(TextDecodingError):
        extract_text("binary.txt", b"\x80\x81\x82\x83")
