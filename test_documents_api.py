import asyncio
import io
import json
import sqlite3
import tempfile
from contextlib import closing

import httpx
import ollama
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from pypdf import PdfWriter

import api
import document_store
from api import app, get_document_workflow, get_store
from document_agent import NOT_FOUND, get_document_agent
from document_store import DocumentStore
from test_document_store import FakeEmbeddings
from test_pdf_reader import make_pdf
from workflow import build_workflow

SESSION = "a" * 43
OTHER_SESSION = "b" * 43

PAGES = [
    "Photosynthesis is how green plants make food from sunlight and water.",
    "The capital of France is Paris, a city on the river Seine.",
    "Cloud computing offers on-demand access to shared computing resources.",
]


class ScriptedModel:
    """Fake async model that returns prepared AIMessages and records its prompts."""

    def __init__(self, replies: list[AIMessage] | None = None) -> None:
        self.replies = list(replies or [])
        self.inputs: list = []

    async def ainvoke(self, messages, config=None, **kwargs):
        self.inputs.append(messages)
        if not self.replies:
            raise AssertionError("the model must not be called")
        return self.replies.pop(0)

    def invoke(self, messages, config=None, **kwargs):
        raise AssertionError("the API must use the async path")


class FailingModel:
    """Fake model that raises a given error on every call."""

    def __init__(self, error: Exception) -> None:
        self.error = error
        self.calls = 0

    async def ainvoke(self, messages, config=None, **kwargs):
        self.calls += 1
        raise self.error

    def invoke(self, messages, config=None, **kwargs):
        raise AssertionError("the API must use the async path")


class SlowModel:
    """Fake model that waits for a long time and records cancellation."""

    def __init__(self) -> None:
        self.cancelled = False

    async def ainvoke(self, messages, config=None, **kwargs):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return AIMessage(content="too late")

    def invoke(self, messages, config=None, **kwargs):
        raise AssertionError("the API must use the async path")


class FailingEmbeddings(FakeEmbeddings):
    """Embeddings that raise a given error on every batch."""

    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        raise self.error


class SlowEmbeddings(FakeEmbeddings):
    """Embeddings that never finish in time."""

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        await asyncio.sleep(30)
        return []


@pytest.fixture(autouse=True)
def preload_calls(monkeypatch):
    """Clear dependency overrides and replace the model warm-up."""
    app.dependency_overrides.clear()
    calls: list[int] = []

    async def fake_preload() -> None:
        calls.append(1)

    monkeypatch.setattr("api.preload_model", fake_preload)
    api.get_store.cache_clear()
    api.get_document_workflow.cache_clear()
    yield calls
    app.dependency_overrides.clear()
    api.get_store.cache_clear()
    api.get_document_workflow.cache_clear()


@pytest.fixture
def store(tmp_path) -> DocumentStore:
    return DocumentStore(FakeEmbeddings(), tmp_path / "documents.db")


@pytest.fixture
def client(store) -> TestClient:
    app.dependency_overrides[get_store] = lambda: store
    # The real workflow would open the real database; use_workflow() sets a fake one.
    app.dependency_overrides[get_document_workflow] = lambda: None
    return TestClient(app)


def upload_bytes(client: TestClient, data: bytes, filename: str = "doc.pdf", headers=None):
    """Send a PDF upload."""
    return client.post(
        "/documents",
        files={"file": (filename, data, "application/pdf")},
        headers=headers or {},
    )


def upload(client: TestClient, pages: list[str], filename: str = "doc.pdf", headers=None):
    """Upload a PDF built from the given pages."""
    return upload_bytes(client, make_pdf(pages), filename, headers)


def answer_reply(quote: str, answer: str) -> AIMessage:
    """Build a JSON reply as the document model would send it."""
    return AIMessage(
        content=json.dumps(
            {
                "question_in_english": "Question in English?",
                "quote": quote,
                "quote_fits": True,
                "expression": "",
                "answer_in_english": answer,
            }
        )
    )


def use_workflow(store: DocumentStore, model) -> None:
    """Make the document endpoints use a graph with the given fake model."""
    app.dependency_overrides[get_document_workflow] = lambda: build_workflow(
        get_document_agent(model), store.search
    )


def count_rows(path, table: str) -> int:
    with closing(sqlite3.connect(path)) as connection:
        return connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def ask(client: TestClient, document_id: str, question: str, session: str = SESSION):
    return client.post(
        f"/documents/{document_id}/ask",
        headers={"X-Session-ID": session},
        json={"question": question},
    )


def test_upload_stores_document_and_returns_counts(client, store):
    response = upload(client, PAGES)
    assert response.status_code == 201
    body = response.json()
    assert set(body) == {"session_id", "document_id", "pages", "chunks"}
    assert len(body["session_id"]) == 43
    assert body["pages"] == 3
    assert body["chunks"] == 3
    assert store.has(body["session_id"], body["document_id"])


def test_upload_reuses_given_session_and_creates_new_one(client):
    first = upload(client, PAGES).json()
    second = upload(client, PAGES, headers={"X-Session-ID": first["session_id"]}).json()
    third = upload(client, PAGES).json()
    assert second["session_id"] == first["session_id"]
    assert second["document_id"] != first["document_id"]
    assert third["session_id"] != first["session_id"]
    assert len(third["session_id"]) == 43


def test_ask_returns_answer_with_checked_source(client, store):
    uploaded = upload(client, PAGES).json()
    model = ScriptedModel(
        [
            answer_reply(
                "The capital of France is Paris", "Paris is the capital of France."
            )
        ]
    )
    use_workflow(store, model)
    response = ask(
        client,
        uploaded["document_id"],
        "Which city is the capital of France?",
        uploaded["session_id"],
    )
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"response", "found", "sources"}
    assert body["response"] == "Paris is the capital of France."
    assert body["found"] is True
    assert len(body["sources"]) == 1
    assert body["sources"][0]["page"] == 2
    assert "Paris" in body["sources"][0]["text"]


def test_ask_not_found_returns_found_false_and_no_sources(client, store):
    uploaded = upload(client, PAGES).json()
    model = ScriptedModel(
        [
            answer_reply(
                "Dinosaurs lived in Dhaka long ago.", "Dinosaurs lived there."
            )
        ]
    )
    use_workflow(store, model)
    response = ask(
        client,
        uploaded["document_id"],
        "Which city is the capital of France?",
        uploaded["session_id"],
    )
    assert response.status_code == 200
    assert response.json() == {
        "response": NOT_FOUND["English"],
        "found": False,
        "sources": [],
    }


def test_other_session_cannot_ask_or_delete(client, store):
    uploaded = upload(client, PAGES).json()
    document_id = uploaded["document_id"]
    model = ScriptedModel(
        [answer_reply("The capital of France is Paris", "Paris is the capital.")]
    )
    use_workflow(store, model)
    question = "Which city is the capital of France?"
    foreign_ask = ask(client, document_id, question, OTHER_SESSION)
    foreign_delete = client.delete(
        f"/documents/{document_id}", headers={"X-Session-ID": OTHER_SESSION}
    )
    unknown_ask = ask(client, "does-not-exist", question, uploaded["session_id"])
    unknown_delete = client.delete(
        "/documents/does-not-exist",
        headers={"X-Session-ID": uploaded["session_id"]},
    )
    expected = {"detail": "Document not found in this session."}
    for response in (foreign_ask, foreign_delete, unknown_ask, unknown_delete):
        assert response.status_code == 404
        assert response.json() == expected
    assert model.inputs == []
    owner_ask = ask(client, document_id, question, uploaded["session_id"])
    assert owner_ask.status_code == 200
    assert owner_ask.json()["found"] is True
    assert len(model.inputs) == 1


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"X-Session-ID": "short"},
        {"X-Session-ID": "a" * 42},
        {"X-Session-ID": "a" * 44},
        {"X-Session-ID": "!" * 43},
    ],
)
def test_ask_requires_valid_session_header(client, store, headers):
    uploaded = upload(client, PAGES).json()
    model = ScriptedModel([])
    use_workflow(store, model)
    response = client.post(
        f"/documents/{uploaded['document_id']}/ask",
        headers=headers,
        json={"question": "Which city is the capital of France?"},
    )
    assert response.status_code == 422
    assert model.inputs == []


@pytest.mark.parametrize("headers", [{}, {"X-Session-ID": "short"}])
def test_delete_requires_valid_session_header(client, store, headers):
    uploaded = upload(client, PAGES).json()
    response = client.delete(
        f"/documents/{uploaded['document_id']}", headers=headers
    )
    assert response.status_code == 422
    assert store.has(uploaded["session_id"], uploaded["document_id"])


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": ""},
        {"question": "  \n\t "},
        {"question": "a" * (api.MAX_QUESTION_CHARS + 1)},
    ],
)
def test_invalid_question_returns_422_without_model_call(client, store, body):
    uploaded = upload(client, PAGES).json()
    model = ScriptedModel([])
    use_workflow(store, model)
    response = client.post(
        f"/documents/{uploaded['document_id']}/ask",
        headers={"X-Session-ID": uploaded["session_id"]},
        json=body,
    )
    assert response.status_code == 422
    assert model.inputs == []


def test_delete_removes_document(client, store):
    uploaded = upload(client, PAGES).json()
    response = client.delete(
        f"/documents/{uploaded['document_id']}",
        headers={"X-Session-ID": uploaded["session_id"]},
    )
    assert response.status_code == 204
    assert response.content == b""
    assert not store.has(uploaded["session_id"], uploaded["document_id"])
    ask_response = ask(
        client,
        uploaded["document_id"],
        "Which city is the capital of France?",
        uploaded["session_id"],
    )
    assert ask_response.status_code == 404


def test_upload_rejects_non_pdf(client):
    response = upload_bytes(client, b"this is plain text")
    assert response.status_code == 415
    assert response.json() == {"detail": "The file is not a PDF."}


def test_upload_rejects_password_protected_pdf(client):
    writer = PdfWriter(
        clone_from=io.BytesIO(make_pdf(["Protected text with enough words."]))
    )
    writer.encrypt("secret", algorithm="RC4-128")
    buffer = io.BytesIO()
    writer.write(buffer)
    response = upload_bytes(client, buffer.getvalue())
    assert response.status_code == 422
    assert "password-protected" in response.json()["detail"]


def test_upload_rejects_scanned_pdf(client):
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buffer = io.BytesIO()
    writer.write(buffer)
    response = upload_bytes(client, buffer.getvalue())
    assert response.status_code == 422
    assert "Scanned" in response.json()["detail"]


def test_upload_rejects_damaged_pdf(client):
    response = upload_bytes(client, b"%PDF-1.4\n" + b"garbage" * 50)
    assert response.status_code == 422
    assert response.json() == {"detail": "The PDF is damaged and cannot be read."}


def test_upload_requires_file_field(client):
    response = client.post(
        "/documents",
        files={"other": ("doc.pdf", make_pdf(PAGES), "application/pdf")},
    )
    assert response.status_code == 422


def test_upload_rejects_too_much_text(client, monkeypatch):
    monkeypatch.setattr(document_store, "MAX_CHUNKS", 1)
    response = upload(client, PAGES)
    assert response.status_code == 422
    assert "too much text" in response.json()["detail"]


def test_too_large_upload_is_rejected_before_parsing(client, monkeypatch):
    monkeypatch.setattr("api.MAX_UPLOAD_BYTES", 64)
    monkeypatch.setattr(
        "api.extract_pages",
        lambda data: pytest.fail("the upload body must not be parsed"),
    )
    response = upload(client, PAGES)
    assert response.status_code == 413
    assert response.json() == {"detail": "The PDF is larger than 10 MB."}


def test_chunked_upload_without_content_length_is_rejected(client, monkeypatch):
    monkeypatch.setattr(
        "api.extract_pages",
        lambda data: pytest.fail("the upload body must not be parsed"),
    )
    boundary = "testboundary"
    body = (
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="doc.pdf"\r\n'
            "Content-Type: application/pdf\r\n\r\n"
        ).encode()
        + make_pdf(PAGES)
        + f"\r\n--{boundary}--\r\n".encode()
    )

    def chunks():
        yield body

    response = client.post(
        "/documents",
        content=chunks(),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    assert response.status_code == 411
    assert response.json() == {
        "detail": "The upload needs a Content-Length header."
    }


def test_two_megabyte_upload_stays_in_memory(client, tmp_path, monkeypatch):
    def fail(self):
        raise AssertionError("the upload must not spill to a temporary file")

    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", fail)
    pdf = make_pdf(["A small page of readable text."])
    padded = pdf.replace(
        b"startxref", b"% " + b"x" * (2 * 1024 * 1024) + b"\nstartxref", 1
    )
    assert len(padded) > 2 * 1024 * 1024
    response = upload_bytes(client, padded)
    assert response.status_code == 201
    assert response.json()["pages"] == 1
    assert sorted(path.name for path in tmp_path.iterdir()) == ["documents.db"]


def test_evil_filename_changes_nothing(client, tmp_path):
    response = upload(client, PAGES, filename="..\\..\\evil.pdf")
    assert response.status_code == 201
    assert sorted(path.name for path in tmp_path.iterdir()) == ["documents.db"]


@pytest.mark.parametrize(
    ("error", "status_code", "detail_part"),
    [
        (ConnectionError("raw connection failure"), 503, "running"),
        (httpx.ConnectError("raw connect failure"), 503, "running"),
        (ollama.ResponseError("raw response failure", 404), 502, "models"),
        (httpx.ReadTimeout("raw timeout failure"), 504, "time"),
        (httpx.ReadError("raw read failure"), 503, "interrupted"),
    ],
)
def test_upload_reports_embedding_errors(
    client, tmp_path, error, status_code, detail_part
):
    failing = DocumentStore(FailingEmbeddings(error), tmp_path / "documents.db")
    app.dependency_overrides[get_store] = lambda: failing
    response = upload(client, PAGES)
    assert response.status_code == status_code
    detail = response.json()["detail"]
    assert detail_part in detail.lower()
    assert str(error) not in response.text
    assert count_rows(tmp_path / "documents.db", "documents") == 0
    assert count_rows(tmp_path / "documents.db", "chunks") == 0


@pytest.mark.parametrize(
    ("error", "status_code", "detail_part"),
    [
        (ConnectionError("raw connection failure"), 503, "running"),
        (httpx.ConnectError("raw connect failure"), 503, "running"),
        (ollama.ResponseError("raw response failure", 404), 502, "models"),
        (httpx.ReadTimeout("raw timeout failure"), 504, "time"),
        (httpx.ReadError("raw read failure"), 503, "interrupted"),
    ],
)
def test_ask_reports_model_errors(client, store, error, status_code, detail_part):
    uploaded = upload(client, PAGES).json()
    model = FailingModel(error)
    use_workflow(store, model)
    response = ask(
        client,
        uploaded["document_id"],
        "Which city is the capital of France?",
        uploaded["session_id"],
    )
    assert response.status_code == status_code
    detail = response.json()["detail"]
    assert detail_part in detail.lower()
    assert str(error) not in response.text
    assert model.calls == 1


def test_ask_reports_unusable_model_output(client, store):
    uploaded = upload(client, PAGES).json()
    model = ScriptedModel([AIMessage(content="not json at all")])
    use_workflow(store, model)
    response = ask(
        client,
        uploaded["document_id"],
        "Which city is the capital of France?",
        uploaded["session_id"],
    )
    assert response.status_code == 502
    assert "unusable" in response.json()["detail"].lower()
    assert "not json at all" not in response.text


def test_slow_upload_times_out(client, tmp_path, monkeypatch):
    slow = DocumentStore(SlowEmbeddings(), tmp_path / "documents.db")
    app.dependency_overrides[get_store] = lambda: slow
    monkeypatch.setattr("api.UPLOAD_TIMEOUT_SECONDS", 0.2)
    response = upload(client, PAGES)
    assert response.status_code == 504
    assert "time" in response.json()["detail"].lower()
    assert count_rows(tmp_path / "documents.db", "documents") == 0


def test_slow_answer_times_out(client, store, monkeypatch):
    uploaded = upload(client, PAGES).json()
    model = SlowModel()
    use_workflow(store, model)
    monkeypatch.setattr("api.MODEL_TIMEOUT_SECONDS", 0.2)
    response = ask(
        client,
        uploaded["document_id"],
        "Which city is the capital of France?",
        uploaded["session_id"],
    )
    assert response.status_code == 504
    assert "time" in response.json()["detail"].lower()
    assert model.cancelled


def test_preload_runs_once_after_successful_upload(client, preload_calls):
    response = upload(client, PAGES)
    assert response.status_code == 201
    assert len(preload_calls) == 1


def test_preload_does_not_run_after_failed_upload(client, preload_calls):
    response = upload_bytes(client, b"not a pdf")
    assert response.status_code == 415
    assert preload_calls == []
