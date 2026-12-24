"""Read the text of an uploaded PDF and split it into overlapping chunks."""

import io
import json
import re
import subprocess
import sys
from pathlib import Path

MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_PAGES = 50
EXTRACT_TIMEOUT_SECONDS = 30
CHUNK_CHARS = 900
CHUNK_OVERLAP = 150
MIN_PAGE_CHARS = 20

_DAMAGED_MESSAGE = "The PDF is damaged and cannot be read."
_SENTENCE_ENDS = (". ", "? ", "! ", "\u0964 ")


class PdfError(ValueError):
    """A problem with the PDF. The message can be shown to the user."""


class NotAPdfError(PdfError):
    """The uploaded file is not a PDF."""


class PdfTooLargeError(PdfError):
    """The PDF is larger than the size limit."""


def _parse_output(stdout: bytes) -> list[str]:
    try:
        payload = json.loads(stdout.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise PdfError(_DAMAGED_MESSAGE) from None
    if not isinstance(payload, dict):
        raise PdfError(_DAMAGED_MESSAGE)
    if "error" in payload:
        raise PdfError(str(payload["error"]))
    pages = payload.get("pages")
    if not isinstance(pages, list) or not all(isinstance(page, str) for page in pages):
        raise PdfError(_DAMAGED_MESSAGE)
    return pages


def extract_pages(data: bytes) -> list[str]:
    """Return the text of every page, in page order."""
    if len(data) > MAX_PDF_BYTES:
        raise PdfTooLargeError(
            f"The PDF is larger than {MAX_PDF_BYTES // (1024 * 1024)} MB."
        )
    if b"%PDF-" not in data[:1024]:
        raise NotAPdfError("The file is not a PDF.")
    try:
        result = subprocess.run(
            [sys.executable, "-I", str(Path(__file__).resolve())],
            input=data,
            capture_output=True,
            timeout=EXTRACT_TIMEOUT_SECONDS,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired:
        raise PdfError("The PDF took too long to read.") from None
    if result.returncode != 0:
        raise PdfError(_DAMAGED_MESSAGE)
    return _parse_output(result.stdout)


def split_page(text: str) -> list[str]:
    """Split the text of one page into overlapping chunks."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) < MIN_PAGE_CHARS:
        return []
    chunks: list[str] = []
    start = 0
    while True:
        end = min(start + CHUNK_CHARS, len(text))
        if end < len(text):
            # Prefer a sentence end in the second half of the window, then a space.
            cut = max(
                text.rfind(mark, start + CHUNK_CHARS // 2, end)
                for mark in _SENTENCE_ENDS
            )
            if cut < 0:
                cut = text.rfind(" ", start + 1, end)
            if cut > 0:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            return chunks
        # The next chunk starts at a word a little before this one ended.
        # Searching only up to `end` guarantees that no text is skipped.
        space = text.find(" ", max(end - CHUNK_OVERLAP, start + 1), end)
        start = space + 1 if space >= 0 else end


def _read_pdf_in_child() -> dict[str, object]:
    # The API process does not need pypdf; importing it here keeps startup light.
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(sys.stdin.buffer.read()))
    if reader.is_encrypted:
        return {
            "error": "The PDF is password-protected. Save a copy without protection and try again."
        }
    page_count = len(reader.pages)
    if page_count > MAX_PAGES:
        return {"error": f"The PDF has {page_count} pages. The limit is {MAX_PAGES}."}
    pages: list[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        # Lone surrogates cannot be stored or sent as UTF-8; NUL bytes confuse text handling.
        text = text.encode("utf-8", "replace").decode("utf-8").replace("\x00", "")
        pages.append(text)
    if not any(split_page(text) for text in pages):
        return {"error": "The PDF has no readable text. Scanned pages are not supported."}
    return {"pages": pages}


if __name__ == "__main__":
    print(json.dumps(_read_pdf_in_child()))
