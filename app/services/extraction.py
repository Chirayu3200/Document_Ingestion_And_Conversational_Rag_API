"""Text extraction for uploaded PDF and TXT files."""

import codecs
import logging
from dataclasses import dataclass
from pathlib import PurePosixPath

import fitz  # PyMuPDF

from app.core.exceptions import (
    EmptyDocumentError,
    PDFExtractionError,
    TextDecodingError,
    UnsupportedFileTypeError,
)

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: dict[str, str] = {".pdf": "pdf", ".txt": "txt"}


@dataclass(frozen=True)
class PageText:
    """Text of one page. TXT files have a single page with page_number None."""

    page_number: int | None
    text: str


@dataclass(frozen=True)
class ExtractionResult:
    """Consistent output of extraction for every supported file type."""

    filename: str
    file_type: str
    pages: list[PageText]

    @property
    def full_text(self) -> str:
        return "\n\n".join(page.text for page in self.pages)


def extract_text(filename: str, content: bytes) -> ExtractionResult:
    """Extract text from a PDF or TXT upload.

    Raises:
        UnsupportedFileTypeError: the extension is not .pdf or .txt.
        EmptyDocumentError: the file is empty or has no extractable text.
        PDFExtractionError: the PDF is corrupt or password-protected.
        TextDecodingError: the TXT file is not valid UTF-8 or UTF-16.
    """
    safe_name = _safe_filename(filename)
    file_type = _detect_file_type(safe_name)
    if not content:
        raise EmptyDocumentError("The uploaded file is empty.")

    raw_pages = _extract_pdf_pages(content) if file_type == "pdf" else _extract_txt_pages(content)
    pages = [page for page in raw_pages if page.text.strip()]
    if not pages:
        raise EmptyDocumentError(_empty_message(file_type))

    logger.info("Extracted %d page(s) from %s (%s)", len(pages), safe_name, file_type)
    return ExtractionResult(filename=safe_name, file_type=file_type, pages=pages)


def _safe_filename(filename: str) -> str:
    """Drop any directory components so a hostile filename cannot escape."""
    return PurePosixPath(filename.replace("\\", "/")).name


def _detect_file_type(filename: str) -> str:
    extension = PurePosixPath(filename).suffix.lower()
    file_type = SUPPORTED_EXTENSIONS.get(extension)
    if file_type is None:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{extension or filename}'. Only PDF and TXT files are accepted."
        )
    return file_type


def _empty_message(file_type: str) -> str:
    if file_type == "pdf":
        return (
            "The PDF contains no extractable text. Scanned or image-only PDFs are not "
            "supported because OCR is not available."
        )
    return "The text file contains no text."


def _normalise(text: str) -> str:
    """Use \\n line endings and remove NUL characters."""
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")


def _extract_pdf_pages(content: bytes) -> list[PageText]:
    try:
        with fitz.open(stream=content, filetype="pdf") as document:
            if document.needs_pass:
                raise PDFExtractionError("The PDF is password-protected.")
            if document.page_count == 0:
                raise PDFExtractionError("The PDF has no pages.")
            return [
                PageText(page_number=number, text=_normalise(page.get_text()))
                for number, page in enumerate(document, start=1)
            ]
    except PDFExtractionError:
        raise
    except Exception as exc:
        # PyMuPDF raises several exception types for corrupt files; report them all alike.
        logger.warning("PDF extraction failed: %s", exc)
        raise PDFExtractionError("The PDF is corrupt or could not be read.") from exc


def _extract_txt_pages(content: bytes) -> list[PageText]:
    return [PageText(page_number=None, text=_normalise(_decode_text(content)))]


def _decode_text(content: bytes) -> str:
    """Decode UTF-8 (with or without BOM) or BOM-marked UTF-16."""
    if content.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        encoding = "utf-16"
    else:
        encoding = "utf-8-sig"
    try:
        return content.decode(encoding)
    except UnicodeDecodeError as exc:
        raise TextDecodingError() from exc
