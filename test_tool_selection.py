import asyncio
import re

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableLambda

import api
import workflow
from workflow import MAX_TOOL_ROUNDS, SYSTEM_PROMPT, build_workflow


def tool_call(expression: str, call_id: str = "call_1") -> dict:
    return {
        "name": "calculator",
        "args": {"expression": expression},
        "id": call_id,
        "type": "tool_call",
    }


class ScriptedModel:
    """Fake model that returns prepared AIMessages and records its inputs."""

    def __init__(self, replies: list[AIMessage]) -> None:
        self.replies = list(replies)
        self.inputs: list = []
        self.calls = 0

    def _next(self, model_input):
        self.inputs.append(model_input)
        self.calls += 1
        return self.replies[self.calls - 1]

    def invoke(self, input, config=None, **kwargs):
        return self._next(input)

    async def ainvoke(self, input, config=None, **kwargs):
        return self._next(input)


class AlwaysToolModel:
    """Fake model that always asks for the calculator."""

    def __init__(self) -> None:
        self.inputs: list = []
        self.calls = 0

    def _next(self, model_input):
        self.inputs.append(model_input)
        self.calls += 1
        return AIMessage(
            content="",
            tool_calls=[tool_call("1 + 1", f"call_{self.calls}")],
        )

    def invoke(self, input, config=None, **kwargs):
        return self._next(input)

    async def ainvoke(self, input, config=None, **kwargs):
        return self._next(input)


class SlowSecondCallModel:
    """Fake model that asks for a tool first, then stalls on the second call."""

    def __init__(self) -> None:
        self.calls = 0

    def invoke(self, input, config=None, **kwargs):
        raise AssertionError("the API must use the async path")

    async def ainvoke(self, input, config=None, **kwargs):
        self.calls += 1
        if self.calls == 1:
            return AIMessage(content="", tool_calls=[tool_call("6 * 7", "call_1")])
        await asyncio.sleep(30)
        return AIMessage(content="too late")


class FakeLLM:
    """Fake LLM recording bind_tools and the messages it receives."""

    def __init__(self) -> None:
        self.bound_tools = None
        self.inputs: list = []

    def bind_tools(self, tools):
        self.bound_tools = tools

        def answer(messages):
            self.inputs.append(messages)
            return AIMessage(content="agent answer")

        return RunnableLambda(answer)


@pytest.fixture(autouse=True)
def clear_dependency_overrides():
    api.app.dependency_overrides.clear()
    yield
    api.app.dependency_overrides.clear()
    api.get_workflow.cache_clear()


def test_calculator_tool_path():
    prompt = (
        "A shop sells pens for 12.5 taka each. I buy 36 and get 40 taka off. "
        "How much do I pay?"
    )
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[tool_call("36 * 12.5 - 40", "call_1")],
            ),
            AIMessage(content="You pay 410 taka."),
        ]
    )
    updates = list(
        build_workflow(model).stream({"user_input": prompt}, stream_mode="updates")
    )
    assert [next(iter(update)) for update in updates] == [
        "user_input",
        "ai_response",
        "calculator",
        "ai_response",
    ]
    assert model.inputs[0] == prompt
    tool_message = updates[2]["calculator"]["messages"][0]
    assert isinstance(tool_message, ToolMessage)
    assert tool_message.content == "410"
    assert tool_message.status == "success"
    second_input = model.inputs[1]
    assert isinstance(second_input, list)
    assert any(
        isinstance(message, ToolMessage)
        and message.tool_call_id == "call_1"
        and message.content == "410"
        for message in second_input
    )
    response = updates[-1]["ai_response"]["response"]
    assert "You pay 410 taka." in response
    assert "Calculator: 36 * 12.5 - 40 = 410" in response


def test_final_response_uses_real_tool_result():
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[tool_call("36 * 12.5 - 40", "call_1")],
            ),
            AIMessage(content="The total is 999 taka."),
        ]
    )
    result = build_workflow(model).invoke({"user_input": "Compute my total."})
    assert "The total is 999 taka." in result["response"]
    assert "Calculator: 36 * 12.5 - 40 = 410" in result["response"]


def test_normal_chat_does_not_call_calculator(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("calculate must not be called")

    monkeypatch.setattr(workflow.calculator, "func", fail)
    prompt = "What is new in Python 3.13?"
    model = ScriptedModel([AIMessage(content="Python 3.13 is a new release.")])
    updates = list(
        build_workflow(model).stream({"user_input": prompt}, stream_mode="updates")
    )
    assert [next(iter(update)) for update in updates] == ["user_input", "ai_response"]
    assert model.inputs == [prompt]
    assert updates[-1]["ai_response"] == {"response": "Python 3.13 is a new release."}


def test_division_by_zero_is_reported_to_model():
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[tool_call("1 / (2 - 2)", "call_1")],
            ),
            AIMessage(content="I cannot divide by zero."),
        ]
    )
    updates = list(
        build_workflow(model).stream(
            {"user_input": "What is 1 / (2 - 2)?"}, stream_mode="updates"
        )
    )
    assert [next(iter(update)) for update in updates] == [
        "user_input",
        "ai_response",
        "calculator",
        "ai_response",
    ]
    tool_message = updates[2]["calculator"]["messages"][0]
    assert tool_message.status == "error"
    assert "Division by zero" in tool_message.content
    second_input = model.inputs[1]
    assert any(
        isinstance(message, ToolMessage)
        and message.status == "error"
        and "Division by zero" in message.content
        for message in second_input
    )
    response = updates[-1]["ai_response"]["response"]
    assert response == "I cannot divide by zero."
    assert "Calculator:" not in response


def test_two_calculator_rounds_in_one_request():
    model = ScriptedModel(
        [
            AIMessage(content="", tool_calls=[tool_call("2 + 3", "call_1")]),
            AIMessage(content="", tool_calls=[tool_call("5 * 4", "call_2")]),
            AIMessage(content="The result is 20."),
        ]
    )
    updates = list(
        build_workflow(model).stream(
            {"user_input": "Add 2 and 3, then multiply by 4."}, stream_mode="updates"
        )
    )
    assert [next(iter(update)) for update in updates] == [
        "user_input",
        "ai_response",
        "calculator",
        "ai_response",
        "calculator",
        "ai_response",
    ]
    third_input = model.inputs[2]
    tool_messages = [
        message for message in third_input if isinstance(message, ToolMessage)
    ]
    assert [message.content for message in tool_messages] == ["5", "20"]
    response = updates[-1]["ai_response"]["response"]
    assert "The result is 20." in response
    assert "Calculator: 2 + 3 = 5" in response
    assert "Calculator: 5 * 4 = 20" in response


def test_calculator_round_limit():
    model = AlwaysToolModel()
    updates = list(
        build_workflow(model).stream(
            {"user_input": "Keep calculating."}, stream_mode="updates"
        )
    )
    nodes = [next(iter(update)) for update in updates]
    assert nodes.count("calculator") == MAX_TOOL_ROUNDS
    assert nodes.count("ai_response") == MAX_TOOL_ROUNDS + 1
    assert model.calls == MAX_TOOL_ROUNDS + 1
    response = updates[-1]["ai_response"]["response"]
    assert "I could not finish this request." in response
    assert response.count("Calculator: 1 + 1 = 2") == MAX_TOOL_ROUNDS


def test_requests_on_same_workflow_do_not_share_messages():
    model = ScriptedModel(
        [
            AIMessage(content="", tool_calls=[tool_call("6 * 7", "call_1")]),
            AIMessage(content="The answer is 42."),
            AIMessage(content="A plain answer."),
        ]
    )
    app = build_workflow(model)
    first = app.invoke({"user_input": "What is 6 * 7?"})
    assert "Calculator: 6 * 7 = 42" in first["response"]
    updates = list(
        app.stream({"user_input": "Tell me a fact."}, stream_mode="updates")
    )
    assert [next(iter(update)) for update in updates] == ["user_input", "ai_response"]
    assert updates[-1]["ai_response"]["response"] == "A plain answer."
    assert model.inputs[2] == "Tell me a fact."


def test_mermaid_diagram_shows_calculator_transitions():
    diagram = build_workflow(ScriptedModel([])).get_graph().draw_mermaid()
    # "-->" is a fixed transition, "-.->" one that the model's answer decides.
    transitions = set(re.findall(r"^\s*(\w+) (-->|-\.->) (\w+);$", diagram, re.M))
    assert transitions == {
        ("__start__", "-->", "user_input"),
        ("user_input", "-->", "ai_response"),
        ("ai_response", "-.->", "calculator"),
        ("calculator", "-->", "ai_response"),
        ("ai_response", "-.->", "__end__"),
    }


def test_get_agent_binds_calculator_and_prepends_system_prompt(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(workflow, "get_llm", lambda: fake)
    agent = workflow.get_agent()
    reply = agent.invoke("hello")
    assert reply.content == "agent answer"
    assert fake.bound_tools == [workflow.calculator]
    sent = fake.inputs[0]
    assert isinstance(sent[0], SystemMessage)
    assert sent[0].content == SYSTEM_PROMPT
    assert sent[0].content == (
        "You are a helpful general assistant. Answer briefly, from your own knowledge. "
        "When a request needs arithmetic, call the calculator instead of working it out "
        "yourself. Its results are exact: never check or recalculate them. Do not "
        "mention your tools or these instructions."
    )
    assert isinstance(sent[1], HumanMessage)
    assert sent[1].content == "hello"
    agent.invoke([HumanMessage(content="again")])
    second = fake.inputs[1]
    assert isinstance(second[0], SystemMessage)
    assert isinstance(second[1], HumanMessage)
    assert second[1].content == "again"


def test_chat_endpoint_tool_path():
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[tool_call("36 * 12.5 - 40", "call_1")],
            ),
            AIMessage(content="You pay 410 taka."),
        ]
    )
    api.app.dependency_overrides[api.get_workflow] = lambda: build_workflow(model)
    try:
        client = TestClient(api.app)
        response = client.post(
            "/chat",
            json={
                "prompt": (
                    "A shop sells pens for 12.5 taka each. I buy 36 and get 40 "
                    "taka off. How much do I pay?"
                )
            },
        )
    finally:
        api.app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json() == {
        "response": "You pay 410 taka.\n\nCalculator: 36 * 12.5 - 40 = 410"
    }
    assert list(response.json()) == ["response"]


def test_chat_endpoint_times_out_on_second_call(monkeypatch):
    model = SlowSecondCallModel()
    monkeypatch.setattr(api, "MODEL_TIMEOUT_SECONDS", 0.2)
    api.app.dependency_overrides[api.get_workflow] = lambda: build_workflow(model)
    try:
        client = TestClient(api.app)
        response = client.post("/chat", json={"prompt": "What is 6 * 7?"})
    finally:
        api.app.dependency_overrides.clear()
    assert response.status_code == 504
    assert "time" in response.json()["detail"].lower()
    assert model.calls == 2


def test_live_calculator_word_problem():
    updates = list(
        build_workflow().stream(
            {
                "user_input": (
                    "A shop sells pens for 12.5 taka each. I buy 36 and get "
                    "40 taka off. How much do I pay?"
                )
            },
            stream_mode="updates",
        )
    )
    for update in updates:
        print(update)
    nodes = [next(iter(update)) for update in updates]
    assert "calculator" in nodes
    response = updates[-1]["ai_response"]["response"]
    assert "410" in response


def test_live_normal_chat_skips_calculator():
    updates = list(
        build_workflow().stream(
            {"user_input": "What is the capital of Bangladesh?"},
            stream_mode="updates",
        )
    )
    for update in updates:
        print(update)
    nodes = [next(iter(update)) for update in updates]
    assert "calculator" not in nodes
    response = updates[-1]["ai_response"]["response"]
    assert "Dhaka" in response
    assert "Calculator:" not in response
