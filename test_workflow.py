import pytest
from langchain_core.language_models import FakeListChatModel

from llm import get_llm
from workflow import build_workflow


def test_workflow_runs_both_nodes_in_order():
    app = build_workflow(FakeListChatModel(responses=["fake answer"]))
    steps = list(app.stream({"user_input": "  hello  "}, stream_mode="updates"))
    assert steps == [
        {"user_input": {"user_input": "hello"}},
        {"ai_response": {"response": "fake answer"}},
    ]


def test_empty_prompt_is_rejected():
    app = build_workflow(FakeListChatModel(responses=["unused"]))
    with pytest.raises(ValueError, match="empty"):
        app.invoke({"user_input": "   "})


# The tests below need Ollama running with qwen3:4b.


def test_live_model_responds():
    answer = get_llm().invoke("What is 2 + 3? Reply with only the number.").text
    print("\nmodel:", answer)
    assert answer.strip() == "5"  # also fails if thinking text leaks in


def test_live_workflow_responds():
    result = build_workflow().invoke(
        {"user_input": "What is the capital of Bangladesh? Reply with one word."}
    )
    print("\nworkflow:", result["response"])
    assert "dhaka" in result["response"].lower()
    assert "</think>" not in result["response"]
