"""Integration tests of the agent with the real models, through the API."""

import pytest
from fastapi.testclient import TestClient

from agent import build_agent
from api import app, get_agent_workflow, get_memory, get_store
from document_store import DocumentStore, get_embeddings
from memory import ConversationMemory
from test_documents_live import HANDBOOK, upload
from test_pdf_reader import SAMPLE_PDF, make_pdf


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    folder = tmp_path_factory.mktemp("agent")
    store = DocumentStore(get_embeddings(), folder / "documents.db")
    memory = ConversationMemory(folder / "conversations.db")
    agent = build_agent(store, memory)
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_memory] = lambda: memory
    app.dependency_overrides[get_agent_workflow] = lambda: agent
    # All requests share one event loop, so the async Ollama clients are reused.
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def send(client: TestClient, message: str, session=None, document=None) -> dict:
    response = client.post(
        "/agent",
        headers={"X-Session-ID": session} if session else {},
        json={"message": message, "document_id": document},
    )
    assert response.status_code == 200, response.text
    reply = response.json()
    print(f"\n{message} -> {reply['response']!r} {reply['steps']}")
    return reply


def test_live_calculation_and_follow_up(client):
    first = send(client, "What is 15% of 240?")
    assert [(step["tool"], step["result"]) for step in first["steps"]] == [
        ("calculator", "36")
    ]
    assert "36" in first["response"]
    second = send(client, "Now divide that by 6.", first["session_id"])
    assert [(step["tool"], step["result"]) for step in second["steps"]] == [
        ("calculator", "6")
    ]
    assert "6" in second["response"]


def test_live_memory_belongs_to_one_session(client):
    session = send(client, "My name is Nafisa.")["session_id"]
    reply = send(client, "What is my name?", session)
    assert "Nafisa" in reply["response"]
    assert reply["steps"] == []
    assert "Nafisa" not in send(client, "What is my name?")["response"]


def test_live_document_question_follow_up_and_general_question(client):
    pdf = upload(client, SAMPLE_PDF.read_bytes(), "nist.pdf")
    session, document = pdf["session_id"], pdf["document_id"]
    first = send(client, "Who is a private cloud provisioned for?", session, document)
    assert [step["tool"] for step in first["steps"]] == ["document"]
    assert "single organization" in first["response"]
    assert [source["page"] for source in first["sources"]] == [7]
    second = send(client, "And a community cloud?", session, document)
    assert "community" in second["response"]
    assert [source["page"] for source in second["sources"]] == [7]
    general = send(client, "What is the capital of France?", session, document)
    assert "Paris" in general["response"]
    assert general["steps"] == general["sources"] == []


def test_live_plan_uses_the_document_and_then_the_calculator(client):
    pdf = upload(client, make_pdf(HANDBOOK), "handbook.pdf")
    reply = send(
        client,
        "Take the total marks of the course from the document and multiply it by 3.",
        pdf["session_id"],
        pdf["document_id"],
    )
    assert [step["tool"] for step in reply["steps"]] == ["document", "calculator"]
    assert reply["steps"][1]["result"] == "300"
    assert "300" in reply["response"]
    assert [source["page"] for source in reply["sources"]] == [3]
