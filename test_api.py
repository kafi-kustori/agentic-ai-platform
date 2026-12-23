import httpx
import ollama
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models import FakeListChatModel
from pydantic import Field

from api import app, get_workflow
from workflow import build_workflow


class RecordingChatModel(FakeListChatModel):
    """Fake model that records every prompt it receives."""

    prompts: list[str] = Field(default_factory=list)

    def invoke(self, input, config=None, **kwargs):
        self.prompts.append(input)
        return super().invoke(input, config=config, **kwargs)


class FailingModel:
    """Model stand-in that raises a given error on invoke."""

    def __init__(self, error: Exception) -> None:
        self.error = error

    def invoke(self, prompt: str):
        raise self.error


@pytest.fixture(autouse=True)
def reset_dependencies():
    """Clear dependency overrides and the cached workflow around each test."""
    app.dependency_overrides.clear()
    yield
    app.dependency_overrides.clear()
    get_workflow.cache_clear()


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def test_health_returns_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_does_not_build_workflow(client, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("health must not build the workflow")

    monkeypatch.setattr("api.build_workflow", fail)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_returns_response(client):
    fake_model = FakeListChatModel(responses=["fake answer"])
    app.dependency_overrides[get_workflow] = lambda: build_workflow(fake_model)
    response = client.post("/chat", json={"prompt": "hello"})
    assert response.status_code == 200
    assert response.json() == {"response": "fake answer"}


def test_prompt_is_stripped_before_model(client):
    model = RecordingChatModel(responses=["fake answer"])
    app.dependency_overrides[get_workflow] = lambda: build_workflow(model)
    response = client.post("/chat", json={"prompt": "  hello world  "})
    assert response.status_code == 200
    assert response.json() == {"response": "fake answer"}
    assert model.prompts == ["hello world"]


@pytest.mark.parametrize("body", [{"prompt": ""}, {"prompt": "  \n\t "}, {}])
def test_invalid_prompt_returns_422_without_calling_model(client, body):
    model = RecordingChatModel(responses=["unused"])
    app.dependency_overrides[get_workflow] = lambda: build_workflow(model)
    response = client.post("/chat", json=body)
    assert response.status_code == 422
    assert model.prompts == []


@pytest.mark.parametrize(
    ("error", "status_code", "detail_part"),
    [
        (httpx.ConnectError("raw connect failure"), 503, "running"),
        (httpx.TimeoutException("raw timeout failure"), 504, "timed out"),
        (ollama.ResponseError("raw model failure", 404), 502, "model"),
        (httpx.TransportError("raw transport failure"), 503, "connection"),
    ],
)
def test_model_errors_are_mapped(client, error, status_code, detail_part):
    app.dependency_overrides[get_workflow] = lambda: build_workflow(FailingModel(error))
    response = client.post("/chat", json={"prompt": "hello"})
    assert response.status_code == status_code
    detail = response.json()["detail"]
    assert detail_part in detail.lower()
    assert str(error) not in detail
    assert str(error) not in response.text
