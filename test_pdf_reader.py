import io
from pathlib import Path

import pytest
from pypdf import PdfWriter

import pdf_reader
from pdf_reader import (
    CHUNK_CHARS,
    MAX_PAGES,
    NotAPdfError,
    PdfError,
    extract_pages,
    split_page,
)

SAMPLE_PDF = Path(__file__).resolve().parent / "samples" / "nist-cloud-computing.pdf"


def make_pdf(pages: list[str]) -> bytes:
    """Build a small real PDF; every line of a page's text becomes one line of text."""
    objects = [b"<</Type/Catalog/Pages 2 0 R>>", b"", b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    kids = []
    for text in pages:
        lines = text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)").splitlines()
        body = " ".join(f"({line}) Tj T*" for line in lines)
        stream = f"BT /F1 11 Tf 14 TL 50 750 Td {body} ET".encode("latin-1")
        objects.append(b"<</Length %d>>stream\n" % len(stream) + stream + b"\nendstream")
        objects.append(b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Resources<</Font<</F1 3 0 R>>>>/Contents %d 0 R>>" % len(objects))
        kids.append(b"%d 0 R" % len(objects))
    objects[1] = b"<</Type/Pages/Kids[" + b" ".join(kids) + b"]/Count %d>>" % len(kids)
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    return out + b"trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % (len(objects) + 1, xref)


def _overlap(previous: str, current: str) -> int:
    for size in range(min(len(previous), len(current)), 0, -1):
        if previous.endswith(current[:size]):
            return size
    return 0


def _long_text() -> str:
    return " ".join(f"word{number:04d}" for number in range(1, 2000))


def test_extracts_text_of_each_page_in_order():
    pages = extract_pages(
        make_pdf(
            [
                "First page says hello to the reader.",
                "Second page says goodbye to the reader.",
            ]
        )
    )
    assert len(pages) == 2
    assert "First page says hello to the reader." in pages[0]
    assert "Second page says goodbye to the reader." in pages[1]


def test_reads_sample_pdf():
    pages = extract_pages(SAMPLE_PDF.read_bytes())
    assert len(pages) == 7
    normalized = [" ".join(page.lower().split()) for page in pages]
    assert any("on-demand self-service" in page for page in normalized)


@pytest.mark.parametrize("data", [b"", b"hello", b"just a plain text file\n" * 10])
def test_rejects_files_that_are_not_pdfs(data):
    with pytest.raises(NotAPdfError, match="not a PDF"):
        extract_pages(data)


def test_rejects_too_large_pdf_before_starting_child(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("the child process must not be started")

    monkeypatch.setattr(pdf_reader, "MAX_PDF_BYTES", 64)
    monkeypatch.setattr(pdf_reader.subprocess, "run", fail)
    with pytest.raises(PdfError, match="larger than"):
        extract_pages(make_pdf(["Some readable text on this page."]))


def test_rejects_too_many_pages():
    data = make_pdf(["Page text with enough words."] * (MAX_PAGES + 1))
    with pytest.raises(PdfError) as error:
        extract_pages(data)
    message = str(error.value)
    assert f"{MAX_PAGES + 1} pages" in message
    assert f"limit is {MAX_PAGES}" in message


def test_rejects_password_protected_pdf():
    writer = PdfWriter(clone_from=io.BytesIO(make_pdf(["Protected text with enough words."])))
    writer.encrypt("secret", algorithm="RC4-128")
    buffer = io.BytesIO()
    writer.write(buffer)
    with pytest.raises(PdfError, match="password-protected"):
        extract_pages(buffer.getvalue())


def test_rejects_pdf_without_text():
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buffer = io.BytesIO()
    writer.write(buffer)
    with pytest.raises(PdfError, match="Scanned"):
        extract_pages(buffer.getvalue())


def test_rejects_pdf_with_almost_only_spaces():
    with pytest.raises(PdfError, match="no readable text"):
        extract_pages(make_pdf(["a" + " " * 40 + "b"]))


def test_rejects_damaged_pdf():
    with pytest.raises(PdfError) as error:
        extract_pages(b"%PDF-1.4\n" + b"garbage" * 50)
    assert not isinstance(error.value, NotAPdfError)
    message = str(error.value)
    assert "Traceback" not in message
    assert "Error" not in message
    assert "pypdf" not in message.lower()


def test_reports_timeout(monkeypatch):
    monkeypatch.setattr(pdf_reader, "EXTRACT_TIMEOUT_SECONDS", 0.001)
    with pytest.raises(PdfError, match="too long"):
        extract_pages(SAMPLE_PDF.read_bytes())


def test_split_page_short_text_is_one_chunk():
    text = "This is a short page of text."
    assert split_page(text) == [text]


def test_split_page_ignores_empty_text_and_page_numbers():
    assert split_page("") == []
    assert split_page("   \n\t ") == []
    assert split_page("12") == []
    assert split_page("Page 7") == []


def test_split_page_chunks_fit_the_limit():
    chunks = split_page(_long_text())
    assert len(chunks) > 1
    assert all(len(chunk) <= CHUNK_CHARS for chunk in chunks)


def test_split_page_chunks_overlap():
    chunks = split_page(_long_text())
    for previous, current in zip(chunks, chunks[1:]):
        assert _overlap(previous, current) >= 20


def test_split_page_keeps_every_word_in_order():
    words = [f"word{number:04d}" for number in range(1, 1500)]
    chunks = split_page(" ".join(words))
    first_chunk = []
    for word in words:
        for index, chunk in enumerate(chunks):
            if word in chunk:
                first_chunk.append(index)
                break
        else:
            pytest.fail(f"missing word {word}")
    assert first_chunk == sorted(first_chunk)


@pytest.mark.parametrize(
    "text", ["abcdefghij" * 300, "abcdefghij" * 120 + " " + "klmnop" * 50]
)
def test_split_page_keeps_long_runs_without_spaces(text):
    chunks = split_page(text)
    assert "".join(chunks) == text
    assert all(len(chunk) <= CHUNK_CHARS for chunk in chunks)


@pytest.mark.parametrize(
    "sentence",
    ["This is a sentence about clouds. ", "এটি একটি ছোট বাক্য। "],
)
def test_split_page_prefers_sentence_ends(sentence):
    chunks = split_page(sentence * 80)
    end = sentence.strip()[-1]
    assert len(chunks) > 1
    assert all(chunk.endswith(end) for chunk in chunks)
    assert all(len(chunk) <= CHUNK_CHARS for chunk in chunks)
    assert len(chunks[0]) < CHUNK_CHARS
