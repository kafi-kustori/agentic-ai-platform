import asyncio
import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableGenerator, RunnableLambda

import api
import direct_answer
import workflow
from direct_answer import answer_directly
from workflow import SYSTEM_PROMPT, build_workflow


class StreamingLLM:
    """Fake LLM whose bound model streams chunks from an async generator."""

    def __init__(self, make_chunks) -> None:
        self.make_chunks = make_chunks
        self.bound_tools = None
        self.calls = 0
        self.stopped = 0

    def bind_tools(self, tools):
        self.bound_tools = tools

        async def stream(inputs, *args, **kwargs):
            async for _ in inputs:
                self.calls += 1
                try:
                    async for chunk in self.make_chunks(self.calls):
                        yield chunk
                except (asyncio.CancelledError, GeneratorExit):
                    self.stopped += 1
                    raise

        return RunnableGenerator(stream)


class FakeDirectLLM:
    """Fake document LLM that records requests and returns prepared replies."""

    def __init__(self, replies: list[AIMessage]) -> None:
        self.replies = list(replies)
        self.requests: list[list] = []
        self.formats: list[dict] = []

    async def ainvoke(self, messages, config=None, **kwargs):
        self.requests.append(messages)
        self.formats.append(kwargs.get("format"))
        return self.replies.pop(0)


class HangingDirectLLM:
    """Fake document LLM that waits and records cancellation."""

    def __init__(self) -> None:
        self.cancelled = False

    async def ainvoke(self, messages, config=None, **kwargs):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        raise AssertionError("the direct call should have been cancelled")


async def endless_thinking(call: int):
    for _ in range(300):  # a few seconds, far beyond the limits used here
        yield AIMessageChunk(
            content="", additional_kwargs={"reasoning_content": "wait"}
        )
        await asyncio.sleep(0.005)
    raise AssertionError("the model should have been stopped")


def direct_json(**fields) -> AIMessage:
    return AIMessage(content=json.dumps(fields, ensure_ascii=False))


@pytest.fixture(autouse=True)
def fresh_models_and_workflow():
    direct_answer._get_model.cache_clear()
    yield
    api.app.dependency_overrides.clear()
    api.get_workflow.cache_clear()
    direct_answer._get_model.cache_clear()


def test_thinking_then_answer_within_limit(monkeypatch):
    async def chunks(call):
        yield AIMessageChunk(
            content="", additional_kwargs={"reasoning_content": "thinking"}
        )
        yield AIMessageChunk(content="Hello ")
        yield AIMessageChunk(content="world")

    llm = StreamingLLM(chunks)
    monkeypatch.setattr(workflow, "get_llm", lambda: llm)

    async def fail(messages):
        raise AssertionError("answer_directly must not be called")

    monkeypatch.setattr(workflow, "answer_directly", fail)
    result = asyncio.run(workflow.get_agent().ainvoke("hello"))
    assert type(result) is AIMessage
    assert not isinstance(result, AIMessageChunk)
    assert result.content == "Hello world"
    assert llm.stopped == 0
    assert llm.bound_tools == [workflow.calculator]


def test_endless_thinking_falls_back_to_direct_answer(monkeypatch):
    llm = StreamingLLM(endless_thinking)
    monkeypatch.setattr(workflow, "get_llm", lambda: llm)
    monkeypatch.setattr(workflow, "MAX_THINKING_SECONDS", 0.05)
    seen = []

    async def fake_answer(messages):
        seen.append(messages)
        return AIMessage(content="direct answer")

    monkeypatch.setattr(workflow, "answer_directly", fake_answer)
    result = asyncio.run(workflow.get_agent().ainvoke("What is 2 + 3?"))
    assert result.content == "direct answer"
    assert llm.stopped == 1
    assert len(seen) == 1
    assert isinstance(seen[0][0], SystemMessage)
    assert seen[0][0].content == SYSTEM_PROMPT
    assert isinstance(seen[0][1], HumanMessage)
    assert seen[0][1].content == "What is 2 + 3?"
    assert len(seen[0]) == 2


def test_started_answer_is_not_cut(monkeypatch):
    async def chunks(call):
        yield AIMessageChunk(content="Long ")
        await asyncio.sleep(0.15)
        yield AIMessageChunk(content="answer")

    llm = StreamingLLM(chunks)
    monkeypatch.setattr(workflow, "get_llm", lambda: llm)
    monkeypatch.setattr(workflow, "MAX_THINKING_SECONDS", 0.05)

    async def fail(messages):
        raise AssertionError("answer_directly must not be called")

    monkeypatch.setattr(workflow, "answer_directly", fail)
    result = asyncio.run(workflow.get_agent().ainvoke("hi"))
    assert result.content == "Long answer"
    assert llm.stopped == 0


def test_model_is_not_stopped_before_its_first_token(monkeypatch):
    """Ollama starts loading the model again if a request is stopped during loading."""
    loaded = []

    async def chunks(call):
        await asyncio.sleep(0.15)  # loading takes longer than the limit
        loaded.append(True)
        async for chunk in endless_thinking(call):
            yield chunk

    llm = StreamingLLM(chunks)
    monkeypatch.setattr(workflow, "get_llm", lambda: llm)
    monkeypatch.setattr(workflow, "MAX_THINKING_SECONDS", 0.05)

    async def fake_answer(messages):
        await asyncio.sleep(0.05)
        # Ollama answers one request at a time, so the first one must have ended.
        assert llm.stopped == 1
        return AIMessage(content="direct answer")

    monkeypatch.setattr(workflow, "answer_directly", fake_answer)
    result = asyncio.run(workflow.get_agent().ainvoke("What is 2 + 3?"))
    assert loaded == [True]
    assert result.content == "direct answer"


def test_other_timeouts_are_passed_on(monkeypatch):
    async def chunks(call):
        yield AIMessageChunk(
            content="", additional_kwargs={"reasoning_content": "thinking"}
        )
        raise TimeoutError("the connection timed out")

    monkeypatch.setattr(workflow, "get_llm", lambda: StreamingLLM(chunks))

    async def fail(messages):
        raise AssertionError("answer_directly must not be called")

    monkeypatch.setattr(workflow, "answer_directly", fail)
    with pytest.raises(TimeoutError, match="connection"):
        asyncio.run(workflow.get_agent().ainvoke("hi"))


def test_tool_call_is_kept_and_not_cut(monkeypatch):
    async def chunks(call):
        yield AIMessageChunk(
            content="",
            tool_call_chunks=[
                {
                    "name": "calculator",
                    "args": '{"expression": "3 * 20 + 5"}',
                    "id": "call_42",
                    "index": 0,
                    "type": "tool_call_chunk",
                }
            ],
        )
        await asyncio.sleep(0.15)
        yield AIMessageChunk(content="")

    llm = StreamingLLM(chunks)
    monkeypatch.setattr(workflow, "get_llm", lambda: llm)
    monkeypatch.setattr(workflow, "MAX_THINKING_SECONDS", 0.05)
    result = asyncio.run(workflow.get_agent().ainvoke("What is 3 * 20 + 5?"))
    assert llm.stopped == 0
    assert result.content == ""
    assert len(result.tool_calls) == 1
    call = result.tool_calls[0]
    assert call["name"] == "calculator"
    assert call["args"] == {"expression": "3 * 20 + 5"}
    assert call["id"] == "call_42"
    assert call["type"] == "tool_call"


def test_graph_calculator_with_direct_answers(monkeypatch):
    streaming = StreamingLLM(endless_thinking)
    monkeypatch.setattr(workflow, "get_llm", lambda: streaming)
    monkeypatch.setattr(workflow, "MAX_THINKING_SECONDS", 0.05)
    direct = FakeDirectLLM(
        [
            direct_json(expression="3 * 20 + 5", answer_in_english="65"),
            direct_json(answer_in_english="The total is 65."),
        ]
    )
    monkeypatch.setattr(direct_answer, "get_document_llm", lambda: direct)
    result = asyncio.run(
        build_workflow(workflow.get_agent()).ainvoke(
            {"user_input": "What is 3 * 20 + 5?"}
        )
    )
    response = result["response"]
    assert response.startswith("The total is 65.")
    assert response.endswith("Calculator: 3 * 20 + 5 = 65")
    assert streaming.calls == 2
    assert len(direct.requests) == 2
    assert list(direct.formats[0]["properties"]) == [
        "expression",
        "answer_in_english",
    ]
    assert list(direct.formats[1]["properties"]) == ["answer_in_english"]
    second = direct.requests[1]
    assert isinstance(second[-2], ToolMessage)
    assert second[-2].content == "65"
    assert isinstance(second[-1], AIMessage)
    assert second[-1].content == "<think>\n\n</think>\n\n"


def test_answer_directly_requests_fields_and_schema(monkeypatch):
    direct = FakeDirectLLM(
        [
            direct_json(expression="", answer_in_english="Four."),
            direct_json(
                expression="",
                answer_in_english="It is four.",
                answer_in_bangla="উত্তর চার।",
            ),
            direct_json(answer_in_english="Four."),
        ]
    )
    monkeypatch.setattr(direct_answer, "get_document_llm", lambda: direct)

    english_messages = [
        SystemMessage(content="Base rules."),
        HumanMessage(content="What is 2 + 2?"),
    ]
    assert asyncio.run(answer_directly(english_messages)).content == "Four."
    schema = direct.formats[0]
    assert list(schema["properties"]) == ["expression", "answer_in_english"]
    assert schema["required"] == ["expression", "answer_in_english"]
    assert schema["properties"]["expression"] == {
        "type": "string",
        "maxLength": 100,
    }
    assert schema["properties"]["answer_in_english"] == {
        "type": "string",
        "maxLength": 1200,
    }
    sent = direct.requests[0]
    assert sent[0].text == (
        "Base rules.\nReply as JSON with these fields:\n"
        "expression: the calculation the calculator has to do, for example "
        '"3 * 20 + 5", or empty if the request needs no arithmetic.\n'
        "answer_in_english: your answer to the user in English."
    )
    assert isinstance(sent[-1], AIMessage)
    assert sent[-1].content == "<think>\n\n</think>\n\n"

    bangla_messages = [
        SystemMessage(content="Base rules."),
        HumanMessage(content="২ + ২ কত?"),
    ]
    result = asyncio.run(answer_directly(bangla_messages))
    assert result.content == "উত্তর চার।\n\nEnglish: It is four."
    schema = direct.formats[1]
    assert list(schema["properties"]) == [
        "expression",
        "answer_in_english",
        "answer_in_bangla",
    ]
    assert schema["properties"]["answer_in_english"]["maxLength"] == 400
    assert schema["properties"]["answer_in_bangla"]["maxLength"] == 400
    assert schema["required"] == [
        "expression",
        "answer_in_english",
        "answer_in_bangla",
    ]
    sent = direct.requests[1]
    assert "answer_in_bangla: the same answer in simple Bangla." in sent[0].text
    assert isinstance(sent[-1], AIMessage)
    assert sent[-1].content == "<think>\n\n</think>\n\n"

    tool_messages = [
        SystemMessage(content="Base rules."),
        HumanMessage(content="What is 2 + 2?"),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "calculator",
                    "args": {"expression": "2 + 2"},
                    "id": "call_1",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(content="4", tool_call_id="call_1", name="calculator"),
    ]
    assert asyncio.run(answer_directly(tool_messages)).content == "Four."
    schema = direct.formats[2]
    assert list(schema["properties"]) == ["answer_in_english"]
    assert schema["required"] == ["answer_in_english"]
    sent = direct.requests[2]
    assert len(sent) == len(tool_messages) + 1
    assert isinstance(sent[-2], ToolMessage)
    assert isinstance(sent[-1], AIMessage)
    assert sent[-1].content == "<think>\n\n</think>\n\n"


def direct_messages() -> list:
    return [SystemMessage(content="Base rules."), HumanMessage(content="How much?")]


@pytest.mark.parametrize(
    ("expression", "calculated"),
    [("3 * 20 + 5", True), ("", False), ("5", False), ("N/A", False)],
)
def test_expression_is_used_only_when_it_is_a_calculation(
    monkeypatch, expression, calculated
):
    fake = FakeDirectLLM(
        [
            direct_json(
                expression=expression,
                answer_in_english="The answer is 65.",
            )
        ]
    )
    monkeypatch.setattr(direct_answer, "get_document_llm", lambda: fake)
    result = asyncio.run(answer_directly(direct_messages()))
    if calculated:
        assert result.content == ""
        assert len(result.tool_calls) == 1
        call = result.tool_calls[0]
        assert call["name"] == "calculator"
        assert call["args"] == {"expression": expression}
        assert call["type"] == "tool_call"
        assert len(call["id"]) == 32
    else:
        assert result.tool_calls == []
        assert result.content == "The answer is 65."


def test_bangla_answer_includes_both_languages(monkeypatch):
    fake = FakeDirectLLM(
        [
            direct_json(
                expression="",
                answer_in_english="It is four.",
                answer_in_bangla="উত্তর চার।",
            )
        ]
    )
    monkeypatch.setattr(direct_answer, "get_document_llm", lambda: fake)
    messages = [
        SystemMessage(content="Base rules."),
        HumanMessage(content="২ + ২ কত?"),
    ]
    result = asyncio.run(answer_directly(messages))
    assert result.content == "উত্তর চার।\n\nEnglish: It is four."


def test_broken_bangla_answer_is_left_out(monkeypatch):
    fake = FakeDirectLLM(
        [
            direct_json(
                expression="",
                answer_in_english="It is four.",
                answer_in_bangla="উত্তরটি " * 10,
            )
        ]
    )
    monkeypatch.setattr(direct_answer, "get_document_llm", lambda: fake)
    messages = [
        SystemMessage(content="Base rules."),
        HumanMessage(content="২ + ২ কত?"),
    ]
    result = asyncio.run(answer_directly(messages))
    assert result.content == "It is four."
    assert "English:" not in result.content


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "[1, 2]",
        '{"expression": ""}',
        '{"expression": "", "answer_in_english": 5}',
        '{"expression": "", "answer_in_english": "   "}',
    ],
)
def test_unusable_direct_replies_raise_timeout(monkeypatch, content):
    fake = FakeDirectLLM([AIMessage(content=content)])
    monkeypatch.setattr(direct_answer, "get_document_llm", lambda: fake)
    messages = [
        SystemMessage(content="Base rules."),
        HumanMessage(content="What is 2 + 2?"),
    ]
    with pytest.raises(TimeoutError) as error:
        asyncio.run(answer_directly(messages))
    assert error.value.__cause__ is None


def test_chat_endpoint_returns_direct_answer_after_long_thinking(monkeypatch):
    streaming = StreamingLLM(endless_thinking)
    monkeypatch.setattr(workflow, "get_llm", lambda: streaming)
    monkeypatch.setattr(workflow, "MAX_THINKING_SECONDS", 0.05)
    direct = FakeDirectLLM(
        [direct_json(expression="", answer_in_english="Direct answer.")]
    )
    monkeypatch.setattr(direct_answer, "get_document_llm", lambda: direct)
    api.app.dependency_overrides[api.get_workflow] = lambda: build_workflow(
        workflow.get_agent()
    )
    try:
        response = TestClient(api.app).post("/chat", json={"prompt": "Hello?"})
    finally:
        api.app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json() == {"response": "Direct answer."}


def test_chat_endpoint_returns_504_for_unusable_direct_reply(monkeypatch):
    streaming = StreamingLLM(endless_thinking)
    monkeypatch.setattr(workflow, "get_llm", lambda: streaming)
    monkeypatch.setattr(workflow, "MAX_THINKING_SECONDS", 0.05)
    direct = FakeDirectLLM([AIMessage(content="not json")])
    monkeypatch.setattr(direct_answer, "get_document_llm", lambda: direct)
    api.app.dependency_overrides[api.get_workflow] = lambda: build_workflow(
        workflow.get_agent()
    )
    try:
        response = TestClient(api.app).post("/chat", json={"prompt": "Hello?"})
    finally:
        api.app.dependency_overrides.clear()
    assert response.status_code == 504
    assert "time" in response.json()["detail"].lower()


def test_chat_endpoint_times_out_when_direct_call_hangs(monkeypatch):
    streaming = StreamingLLM(endless_thinking)
    monkeypatch.setattr(workflow, "get_llm", lambda: streaming)
    monkeypatch.setattr(workflow, "MAX_THINKING_SECONDS", 0.05)
    monkeypatch.setattr(api, "MODEL_TIMEOUT_SECONDS", 1.0)
    direct = HangingDirectLLM()
    monkeypatch.setattr(direct_answer, "get_document_llm", lambda: direct)
    api.app.dependency_overrides[api.get_workflow] = lambda: build_workflow(
        workflow.get_agent()
    )
    try:
        response = TestClient(api.app).post("/chat", json={"prompt": "Hello?"})
    finally:
        api.app.dependency_overrides.clear()
    assert response.status_code == 504
    assert "time" in response.json()["detail"].lower()
    assert direct.cancelled
    assert streaming.stopped == 1


def test_sync_path_never_uses_timeout_or_direct_answer(monkeypatch):
    class SyncLLM:
        def __init__(self) -> None:
            self.bound_tools = None

        def bind_tools(self, tools):
            self.bound_tools = tools
            return RunnableLambda(
                lambda messages: AIMessage(content="sync answer")
            )

    llm = SyncLLM()
    monkeypatch.setattr(workflow, "get_llm", lambda: llm)
    monkeypatch.setattr(workflow, "MAX_THINKING_SECONDS", 0.0)

    async def fail(messages):
        raise AssertionError("answer_directly must not be called")

    monkeypatch.setattr(workflow, "answer_directly", fail)
    result = workflow.get_agent().invoke("hello")
    assert result.content == "sync answer"
    assert llm.bound_tools == [workflow.calculator]


def test_thinking_limits_fit_in_chat_timeout():
    assert workflow.MAX_THINKING_SECONDS == 40.0
    assert (
        api.DEFAULT_MODEL_TIMEOUT_SECONDS - 2 * workflow.MAX_THINKING_SECONDS >= 30
    )


# The test below needs Ollama running with qwen3:4b.


def test_live_chat_answers_although_its_thinking_is_cut(monkeypatch):
    monkeypatch.setattr(workflow, "MAX_THINKING_SECONDS", 1.0)
    direct_calls = []

    async def counted(messages):
        direct_calls.append(messages)
        return await answer_directly(messages)

    monkeypatch.setattr(workflow, "answer_directly", counted)
    reply = TestClient(api.app).post("/chat", json={"prompt": "What is 127 * 43?"})
    print("\nchat:", reply.json())
    assert reply.status_code == 200
    assert direct_calls
    assert "Calculator: 127 * 43 = 5461" in reply.json()["response"]
