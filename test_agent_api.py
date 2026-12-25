import asyncio
import json

import httpx
import ollama
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import api
from agent import build_agent
from api import app, get_agent_workflow, get_memory, get_store
from document_store import DocumentStore
from memory import ConversationMemory
from test_document_store import FakeEmbeddings
from test_pdf_reader import make_pdf

SESSION = "a" * 43
OTHER_SESSION = "b" * 43
PAGES = ["The report has 12 pages.", "The capital of France is Paris."]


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


class FakeDocumentWorkflow:
    """Fake document workflow that returns prepared results."""

    def __init__(self, results: list[dict] | None = None) -> None:
        self.results = list(results or [])

    async def ainvoke(self, state: dict) -> dict:
        if not self.results:
            raise AssertionError("the document workflow must not be called")
        return self.results.pop(0)


def reply(payload: dict) -> AIMessage:
    """Build a JSON reply as the agent model would send it."""
    return AIMessage(content=json.dumps(payload))


def planner(question: str = "Question?", steps=None) -> AIMessage:
    """Build a planner reply."""
    return reply({"question": question, "steps": list(steps or [])})


def answer(english: str = "Answer.") -> AIMessage:
    """Build a final answer reply."""
    return reply({"answer_in_english": english})


def upload(client: TestClient, pages: list[str]):
    """Upload a PDF built from the given pages."""
    return client.post(
        "/documents",
        files={"file": ("doc.pdf", make_pdf(pages), "application/pdf")},
    )


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    """Clear caches and overrides, and replace the model warm-up."""
    app.dependency_overrides.clear()
    api.get_store.cache_clear()
    api.get_memory.cache_clear()
    api.get_agent_workflow.cache_clear()

    async def fake_preload() -> None:
        return None

    monkeypatch.setattr("api.preload_model", fake_preload)
    yield
    app.dependency_overrides.clear()
    api.get_store.cache_clear()
    api.get_memory.cache_clear()
    api.get_agent_workflow.cache_clear()


@pytest.fixture
def store(tmp_path) -> DocumentStore:
    return DocumentStore(FakeEmbeddings(), tmp_path / "documents.db")


@pytest.fixture
def conversations(tmp_path) -> ConversationMemory:
    return ConversationMemory(tmp_path / "conversations.db")


@pytest.fixture
def client(store, conversations) -> TestClient:
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_memory] = lambda: conversations
    # The real graph would open the real database; use_agent() sets a fake one.
    app.dependency_overrides[get_agent_workflow] = lambda: None
    return TestClient(app)


def use_agent(store: DocumentStore, conversations: ConversationMemory, model) -> None:
    """Make the agent endpoint use a graph with the given fake model."""
    workflow = FakeDocumentWorkflow([])
    graph = build_agent(store, conversations, llm=model, document_workflow=workflow)
    app.dependency_overrides[get_agent_workflow] = lambda: graph


def test_agent_creates_and_reuses_session_id(client, store, conversations):
    model = ScriptedModel(
        [
            planner("What is 2 + 2?"),
            answer("Four."),
            planner("Again?"),
            answer("Four again."),
            planner("Third?"),
            answer("Four a third time."),
        ]
    )
    use_agent(store, conversations, model)
    first = client.post("/agent", json={"message": "2 + 2?"})
    assert first.status_code == 200
    body = first.json()
    assert set(body) == {"session_id", "response", "steps", "sources"}
    assert body["response"] == "Four."
    assert body["steps"] == []
    assert body["sources"] == []
    assert len(body["session_id"]) == 43
    second = client.post(
        "/agent",
        headers={"X-Session-ID": body["session_id"]},
        json={"message": "again?"},
    )
    assert second.status_code == 200
    assert second.json()["session_id"] == body["session_id"]
    third = client.post("/agent", json={"message": "third?"})
    assert third.status_code == 200
    assert third.json()["session_id"] != body["session_id"]
    turns = client.get(
        "/conversation", headers={"X-Session-ID": body["session_id"]}
    ).json()["turns"]
    assert turns == [
        {"message": "2 + 2?", "response": "Four."},
        {"message": "again?", "response": "Four again."},
    ]


def test_agent_returns_steps_and_sources_with_document(client, store, conversations):
    uploaded = upload(client, PAGES).json()
    source = {"page": 1, "text": "The report has 12 pages."}
    doc = FakeDocumentWorkflow(
        [{"response": "The report has 12 pages.", "source": source}]
    )
    model = ScriptedModel(
        [
            planner(
                "How many pages?",
                [{"tool": "document", "input": "page count"}],
            )
        ]
    )
    graph = build_agent(store, conversations, llm=model, document_workflow=doc)
    app.dependency_overrides[get_agent_workflow] = lambda: graph
    response = client.post(
        "/agent",
        headers={"X-Session-ID": uploaded["session_id"]},
        json={"message": "How many pages?", "document_id": uploaded["document_id"]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["session_id"] == uploaded["session_id"]
    assert body["response"] == "The report has 12 pages."
    assert body["steps"] == [
        {
            "tool": "document",
            "input": "page count",
            "result": "The report has 12 pages.",
            "ok": True,
        }
    ]
    assert body["sources"] == [source]


def test_agent_returns_404_for_document_of_another_session(
    client, store, conversations
):
    uploaded = upload(client, PAGES).json()
    model = ScriptedModel([planner("Pages?"), answer("Twelve.")])
    use_agent(store, conversations, model)
    for session, document_id in (
        (OTHER_SESSION, uploaded["document_id"]),
        (uploaded["session_id"], "does-not-exist"),
    ):
        response = client.post(
            "/agent",
            headers={"X-Session-ID": session},
            json={"message": "How many pages?", "document_id": document_id},
        )
        assert response.status_code == 404
        assert response.json() == {"detail": "Document not found in this session."}
    assert model.inputs == []
    owner = client.post(
        "/agent",
        headers={"X-Session-ID": uploaded["session_id"]},
        json={"message": "How many pages?", "document_id": uploaded["document_id"]},
    )
    assert owner.status_code == 200
    assert len(model.inputs) == 2


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"message": ""},
        {"message": "  \n\t "},
        {"message": "a" * (api.MAX_MESSAGE_CHARS + 1)},
    ],
)
def test_invalid_message_returns_422_without_model_call(
    client, store, conversations, body
):
    model = ScriptedModel([])
    use_agent(store, conversations, model)
    response = client.post("/agent", json=body)
    assert response.status_code == 422
    assert model.inputs == []


@pytest.mark.parametrize(
    "session",
    ["short", "a" * 42, "a" * 44, "!" * 43],
)
def test_malformed_session_header_returns_422(client, store, conversations, session):
    model = ScriptedModel([])
    use_agent(store, conversations, model)
    response = client.post(
        "/agent", headers={"X-Session-ID": session}, json={"message": "Hello"}
    )
    assert response.status_code == 422
    assert model.inputs == []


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
def test_agent_reports_model_errors(
    client, store, conversations, error, status_code, detail_part
):
    model = FailingModel(error)
    use_agent(store, conversations, model)
    response = client.post("/agent", json={"message": "Hello"})
    assert response.status_code == status_code
    detail = response.json()["detail"]
    assert detail_part in detail.lower()
    assert str(error) not in response.text
    assert model.calls == 1


def test_agent_reports_unusable_answer(client, store, conversations):
    model = ScriptedModel([planner("Hello?"), AIMessage(content="not json")])
    use_agent(store, conversations, model)
    response = client.post(
        "/agent", headers={"X-Session-ID": SESSION}, json={"message": "Hello"}
    )
    assert response.status_code == 502
    assert "unusable" in response.json()["detail"].lower()
    assert "not json" not in response.text
    assert conversations.last(SESSION, 10) == []


def test_slow_agent_times_out(client, store, conversations, monkeypatch):
    model = SlowModel()
    use_agent(store, conversations, model)
    monkeypatch.setattr("api.MODEL_TIMEOUT_SECONDS", 0.2)
    response = client.post(
        "/agent", headers={"X-Session-ID": SESSION}, json={"message": "Hello"}
    )
    assert response.status_code == 504
    assert "time" in response.json()["detail"].lower()
    assert model.cancelled


def test_conversation_endpoints(client, store, conversations):
    model = ScriptedModel(
        [
            planner("First question?"),
            answer("First answer."),
            planner("Second question?"),
            answer("Second answer."),
        ]
    )
    use_agent(store, conversations, model)
    headers = {"X-Session-ID": SESSION}
    for message in ("first", "second"):
        response = client.post("/agent", headers=headers, json={"message": message})
        assert response.status_code == 200
    conversations.add(
        OTHER_SESSION,
        {
            "message": "keep",
            "question": "Keep?",
            "response": "Kept.",
            "english": "Kept.",
        },
    )
    missing = client.get("/conversation")
    assert missing.status_code == 422
    short = client.get("/conversation", headers={"X-Session-ID": "short"})
    assert short.status_code == 422
    listed = client.get("/conversation", headers=headers)
    assert listed.status_code == 200
    assert listed.json() == {
        "turns": [
            {"message": "first", "response": "First answer."},
            {"message": "second", "response": "Second answer."},
        ]
    }
    other = client.get("/conversation", headers={"X-Session-ID": OTHER_SESSION})
    assert other.json() == {"turns": [{"message": "keep", "response": "Kept."}]}
    cleared = client.delete("/conversation", headers=headers)
    assert cleared.status_code == 204
    assert cleared.content == b""
    assert client.get("/conversation", headers=headers).json() == {"turns": []}
    assert (
        client.get("/conversation", headers={"X-Session-ID": OTHER_SESSION}).json()
        == {"turns": [{"message": "keep", "response": "Kept."}]}
    )
    for method in (client.delete, client.get):
        assert method("/conversation").status_code == 422


def test_conversation_returns_last_fifty_turns_oldest_first(client, conversations):
    for number in range(1, 56):
        conversations.add(
            SESSION,
            {
                "message": f"m{number}",
                "question": f"q{number}",
                "response": f"r{number}",
                "english": f"e{number}",
            },
        )
    response = client.get("/conversation", headers={"X-Session-ID": SESSION})
    assert response.status_code == 200
    turns = response.json()["turns"]
    assert len(turns) == 50
    assert turns[0] == {"message": "m6", "response": "r6"}
    assert turns[-1] == {"message": "m55", "response": "r55"}


def test_existing_endpoints_still_exist(client):
    routes: dict[str, set[str]] = {}
    for route in app.routes:
        path = getattr(route, "path", None)
        if path is not None:
            methods = getattr(route, "methods", None) or set()
            routes.setdefault(path, set()).update(methods)
    for path in (
        "/health",
        "/chat",
        "/documents",
        "/documents/{document_id}/ask",
        "/documents/{document_id}",
    ):
        assert path in routes
    assert "POST" in routes["/documents/{document_id}/ask"]
    assert "DELETE" in routes["/documents/{document_id}"]
    assert routes["/agent"] >= {"POST"}
    assert routes["/conversation"] >= {"GET", "DELETE"}
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}
