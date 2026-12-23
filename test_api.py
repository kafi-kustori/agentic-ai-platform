import asyncio

import httpx
import ollama
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models import FakeListChatModel
from langchain_core.messages import AIMessage
from pydantic import Field

from api import app, get_model_timeout_seconds, get_workflow
from workflow import build_workflow


class RecordingChatModel(FakeListChatModel):
    """Fake model that records every prompt it receives."""

    prompts: list[str] = Field(default_factory=list)

    def invoke(self, input, config=None, **kwargs):
        self.prompts.append(input)
        return super().invoke(input, config=config, **kwargs)

    async def ainvoke(self, input, config=None, **kwargs):
        self.prompts.append(input)
        return await super().ainvoke(input, config=config, **kwargs)


class FailingModel:
    """Model stand-in that raises a given error on invoke."""

    def __init__(self, error: Exception) -> None:
        self.error = error

    def invoke(self, prompt: str):
        raise self.error

    async def ainvoke(self, prompt: str):
        raise self.error


class SlowModel:
    """Fake model that waits for a long time and records cancellation."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cancelled = False

    def invoke(self, prompt: str):
        raise AssertionError("the API must use the async model path")

    async def ainvoke(self, prompt: str):
        self.started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return AIMessage(content="slow answer")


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
        (httpx.TimeoutException("raw timeout failure"), 504, "time"),
        (TimeoutError("raw deadline failure"), 504, "time"),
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


def test_chat_times_out_and_cancels_model(client, monkeypatch):
    model = SlowModel()
    monkeypatch.setattr("api.MODEL_TIMEOUT_SECONDS", 0.05)
    app.dependency_overrides[get_workflow] = lambda: build_workflow(model)
    response = client.post("/chat", json={"prompt": "hello"})
    assert response.status_code == 504
    assert "time" in response.json()["detail"].lower()
    assert model.cancelled


def test_health_responds_while_chat_is_pending(monkeypatch):
    model = SlowModel()
    monkeypatch.setattr("api.MODEL_TIMEOUT_SECONDS", 0.5)
    app.dependency_overrides[get_workflow] = lambda: build_workflow(model)

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as async_client:
            chat_task = asyncio.create_task(
                async_client.post("/chat", json={"prompt": "hello"})
            )
            await asyncio.wait_for(model.started.wait(), timeout=0.2)
            health_response = await async_client.get("/health")
            assert health_response.status_code == 200
            assert health_response.json() == {"status": "ok"}
            assert not chat_task.done()
            chat_response = await chat_task
            assert chat_response.status_code == 504

    asyncio.run(scenario())
    assert model.cancelled


def test_chat_succeeds_with_timeout_active(client, monkeypatch):
    monkeypatch.setattr("api.MODEL_TIMEOUT_SECONDS", 5.0)
    fake_model = FakeListChatModel(responses=["fake answer"])
    app.dependency_overrides[get_workflow] = lambda: build_workflow(fake_model)
    response = client.post("/chat", json={"prompt": "hello"})
    assert response.status_code == 200
    assert response.json() == {"response": "fake answer"}


def test_model_timeout_defaults_when_unset(monkeypatch):
    monkeypatch.delenv("MODEL_TIMEOUT_SECONDS", raising=False)
    assert get_model_timeout_seconds() == 120.0


@pytest.mark.parametrize("raw", ["", "   "])
def test_model_timeout_blank_uses_default(monkeypatch, raw):
    monkeypatch.setenv("MODEL_TIMEOUT_SECONDS", raw)
    assert get_model_timeout_seconds() == 120.0


def test_model_timeout_reads_valid_value(monkeypatch):
    monkeypatch.setenv("MODEL_TIMEOUT_SECONDS", "45.5")
    assert get_model_timeout_seconds() == 45.5


@pytest.mark.parametrize("raw", ["abc", "0", "-5", "nan", "inf"])
def test_model_timeout_rejects_invalid_value(monkeypatch, raw):
    monkeypatch.setenv("MODEL_TIMEOUT_SECONDS", raw)
    with pytest.raises(ValueError, match="MODEL_TIMEOUT_SECONDS"):
        get_model_timeout_seconds()
