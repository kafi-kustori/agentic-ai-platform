import asyncio
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agent import HISTORY_TURNS, MAX_STEPS, build_agent
from document_agent import ModelAnswerError
from document_store import DocumentStore
from memory import ConversationMemory
from test_document_store import FakeEmbeddings

BANGLA_QUESTION = "রাজধানী কোথায়?"
BANGLA_ANSWER = "রাজধানী ঢাকা।"
EXCERPT = {"page": 2, "text": "The report has 12 pages."}


class ScriptedModel:
    """Fake async model that returns prepared replies and records its prompts."""

    def __init__(self, replies: list | None = None) -> None:
        self.replies = list(replies or [])
        self.inputs: list = []
        self.schemas: list = []

    async def ainvoke(self, messages, config=None, **kwargs):
        self.inputs.append(messages)
        self.schemas.append(kwargs.get("format"))
        if not self.replies:
            raise AssertionError("the model must not be called")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, dict):
            return AIMessage(content=json.dumps(reply))
        if isinstance(reply, str):
            return AIMessage(content=reply)
        return reply

    def invoke(self, messages, config=None, **kwargs):
        raise AssertionError("the agent must use the async path")


class FakeDocumentWorkflow:
    """Fake document workflow that returns prepared results and records its inputs."""

    def __init__(self, results: list[dict] | None = None) -> None:
        self.results = list(results or [])
        self.inputs: list[dict] = []

    async def ainvoke(self, state: dict) -> dict:
        self.inputs.append(state)
        if not self.results:
            raise AssertionError("the document workflow must not be called")
        return self.results.pop(0)


def planner_reply(question: str = "Question in English?", steps=None) -> dict:
    """Build a planner reply."""
    return {"question": question, "steps": list(steps or [])}


def answer_reply(english: str = "The answer.", bangla: str | None = None) -> dict:
    """Build a final answer reply."""
    payload = {"answer_in_english": english}
    if bangla is not None:
        payload["answer_in_bangla"] = bangla
    return payload


def human_text(messages) -> str:
    """Join the human messages of a prompt."""
    return "\n".join(
        message.content for message in messages if isinstance(message, HumanMessage)
    )


def tool_enum(model: ScriptedModel, call: int = 0) -> list[str]:
    """Return the tool choices the planner schema offered."""
    schema = model.schemas[call]
    return schema["properties"]["steps"]["items"]["properties"]["tool"]["enum"]


@pytest.fixture
def memory(tmp_path) -> ConversationMemory:
    return ConversationMemory(tmp_path / "conversations.db")


@pytest.fixture
def store(tmp_path) -> DocumentStore:
    return DocumentStore(FakeEmbeddings(), tmp_path / "documents.db")


def run(
    model: ScriptedModel,
    memory: ConversationMemory,
    store: DocumentStore,
    message: str = "Hello",
    session_id: str = "session-1",
    document_id: str | None = None,
    document_workflow: FakeDocumentWorkflow | None = None,
) -> dict:
    """Run the agent once with the given fakes and return the final state."""
    workflow = document_workflow or FakeDocumentWorkflow([])
    agent = build_agent(store, memory, llm=model, document_workflow=workflow)
    state = {
        "session_id": session_id,
        "document_id": document_id,
        "message": message,
    }
    return asyncio.run(agent.ainvoke(state))


def test_no_tool_answers_and_remembers(memory, store):
    model = ScriptedModel(
        [
            planner_reply("What is the capital of France?", []),
            answer_reply("Paris is the capital."),
        ]
    )
    result = run(model, memory, store, message="capital of France?")
    assert result["response"] == "Paris is the capital."
    assert result["english"] == "Paris is the capital."
    assert result["question"] == "What is the capital of France?"
    assert result["plan"] == []
    assert result["steps"] == []
    assert result["sources"] == []
    assert len(model.inputs) == 2
    assert tool_enum(model) == ["none", "calculator"]
    assert "document:" not in model.inputs[0][0].content
    assert model.schemas[1]["properties"]["answer_in_english"]["maxLength"] == 1200
    assert "answer_in_bangla" not in model.schemas[1]["properties"]
    assert memory.last("session-1", 10) == [
        {
            "message": "capital of France?",
            "question": "What is the capital of France?",
            "response": "Paris is the capital.",
            "english": "Paris is the capital.",
        }
    ]


def test_one_calculation_uses_plain_arithmetic(memory, store):
    model = ScriptedModel(
        [
            planner_reply(
                "What is 2 + 3 * 4?",
                [{"tool": "calculator", "input": "2 + 3 * 4"}],
            ),
            answer_reply("The result is 14."),
        ]
    )
    result = run(model, memory, store, message="2 + 3 * 4")
    assert result["steps"] == [
        {"tool": "calculator", "input": "2 + 3 * 4", "result": "14", "ok": True}
    ]
    assert result["response"] == "The result is 14."
    assert len(model.inputs) == 2
    answer_prompt = human_text(model.inputs[1])
    assert "2 + 3 * 4" in answer_prompt
    assert "14" in answer_prompt


def test_calculation_uses_document_result_and_planned_order(memory, store):
    stored = asyncio.run(store.add("session-1", [EXCERPT["text"]]))
    doc = FakeDocumentWorkflow([{"response": EXCERPT["text"], "source": EXCERPT}])
    model = ScriptedModel(
        [
            planner_reply(
                "How many pages are in two copies?",
                [
                    {"tool": "document", "input": "how many pages the report has"},
                    {"tool": "calculator", "input": "twice the number of pages"},
                ],
            ),
            {"expression": "12 * 2"},
            answer_reply("The report has 24 pages in two copies."),
        ]
    )
    result = run(
        model,
        memory,
        store,
        message="twice the pages?",
        document_id=stored.document_id,
        document_workflow=doc,
    )
    assert [step["tool"] for step in result["steps"]] == ["document", "calculator"]
    assert result["steps"][0]["ok"] is True
    assert result["steps"][1] == {
        "tool": "calculator",
        "input": "12 * 2",
        "result": "24",
        "ok": True,
    }
    assert result["sources"] == [EXCERPT]
    assert doc.inputs == [
        {
            "user_input": "how many pages the report has",
            "session_id": "session-1",
            "document_id": stored.document_id,
        }
    ]
    planner_prompt = human_text(model.inputs[0])
    assert "<excerpt>" in planner_prompt
    assert EXCERPT["text"][:300] in planner_prompt
    assert "document" in tool_enum(model)
    assert "document:" in model.inputs[0][0].content
    expression_prompt = human_text(model.inputs[1])
    assert EXCERPT["text"] in expression_prompt
    assert "twice the number of pages" in expression_prompt
    assert "How many pages are in two copies?" in expression_prompt
    assert model.schemas[1]["properties"]["expression"]["maxLength"] == 100
    assert len(model.inputs) == 3


def test_single_document_step_is_the_final_answer(memory, store):
    stored = asyncio.run(store.add("session-1", [EXCERPT["text"]]))
    final = "রিপোর্টে ১২ পৃষ্ঠা আছে।\n\nEnglish: The report has 12 pages."
    doc = FakeDocumentWorkflow([{"response": final, "source": EXCERPT}])
    model = ScriptedModel(
        [
            planner_reply(
                "How many pages?", [{"tool": "document", "input": "page count"}]
            )
        ]
    )
    result = run(
        model,
        memory,
        store,
        message="how many pages?",
        document_id=stored.document_id,
        document_workflow=doc,
    )
    assert len(model.inputs) == 1
    assert result["response"] == final
    assert result["english"] == "The report has 12 pages."
    assert result["steps"] == [
        {"tool": "document", "input": "page count", "result": final, "ok": True}
    ]
    assert result["sources"] == [EXCERPT]


def test_document_step_without_source_is_not_ok(memory, store):
    stored = asyncio.run(store.add("session-1", [EXCERPT["text"]]))
    doc = FakeDocumentWorkflow([{"response": "No answer.", "source": None}])
    model = ScriptedModel(
        [planner_reply("Pages?", [{"tool": "document", "input": "page count"}])]
    )
    result = run(
        model,
        memory,
        store,
        message="pages?",
        document_id=stored.document_id,
        document_workflow=doc,
    )
    assert result["steps"][0]["ok"] is False
    assert result["sources"] == []
    assert result["response"] == "No answer."
    assert len(model.inputs) == 1


def test_same_source_from_two_document_steps_is_kept_once(memory, store):
    stored = asyncio.run(store.add("session-1", [EXCERPT["text"]]))
    doc = FakeDocumentWorkflow(
        [
            {"response": EXCERPT["text"], "source": EXCERPT},
            {"response": EXCERPT["text"], "source": EXCERPT},
        ]
    )
    model = ScriptedModel(
        [
            planner_reply(
                "Pages?",
                [
                    {"tool": "document", "input": "first"},
                    {"tool": "document", "input": "second"},
                ],
            ),
            answer_reply("Twelve pages."),
        ]
    )
    result = run(
        model,
        memory,
        store,
        message="pages?",
        document_id=stored.document_id,
        document_workflow=doc,
    )
    assert result["sources"] == [EXCERPT]
    assert [step["ok"] for step in result["steps"]] == [True, True]
    assert len(model.inputs) == 2


def test_plan_drops_unknown_tools_and_extra_steps(memory, store):
    model = ScriptedModel(
        [
            planner_reply(
                "Several calculations.",
                [
                    {"tool": "calculator", "input": "1 + 1"},
                    {"tool": "search", "input": "anything"},
                    {"tool": "document", "input": "page count"},
                    {"tool": "calculator", "input": "   "},
                    {"tool": "calculator", "input": "2 + 2"},
                    {"tool": "calculator", "input": "3 + 3"},
                    {"tool": "calculator", "input": "4 + 4"},
                ],
            ),
            answer_reply("The results are 2, 4 and 6."),
        ]
    )
    result = run(model, memory, store, message="add things")
    assert result["plan"] == [
        {"tool": "calculator", "input": "1 + 1"},
        {"tool": "calculator", "input": "2 + 2"},
        {"tool": "calculator", "input": "3 + 3"},
    ]
    assert len(result["plan"]) == MAX_STEPS
    assert [step["input"] for step in result["steps"]] == ["1 + 1", "2 + 2", "3 + 3"]
    assert [step["result"] for step in result["steps"]] == ["2", "4", "6"]
    assert len(model.inputs) == 2


@pytest.mark.parametrize(
    "bad_reply",
    [
        "not json at all",
        "[]",
        {"question": 5, "steps": []},
        {"question": "", "steps": []},
        {"question": "Q", "steps": "not a list"},
    ],
)
def test_unusable_plan_still_gets_an_answer(memory, store, bad_reply):
    model = ScriptedModel([bad_reply, answer_reply("Still answered.")])
    result = run(model, memory, store, message="Hello")
    assert result["question"] == "Hello"
    assert result["plan"] == []
    assert result["steps"] == []
    assert result["response"] == "Still answered."
    assert memory.last("session-1", 10)[0]["question"] == "Hello"


def test_division_by_zero_is_a_failed_step_with_an_answer(memory, store):
    model = ScriptedModel(
        [
            planner_reply("What is 1 / 0?", [{"tool": "calculator", "input": "1 / 0"}]),
            answer_reply("That division is undefined."),
        ]
    )
    result = run(model, memory, store, message="1 / 0")
    assert result["steps"] == [
        {
            "tool": "calculator",
            "input": "1 / 0",
            "result": "Division by zero.",
            "ok": False,
        }
    ]
    assert result["response"] == "That division is undefined."


def test_missing_expression_is_a_failed_step_with_an_answer(memory, store):
    model = ScriptedModel(
        [
            planner_reply(
                "Double the pages.",
                [{"tool": "calculator", "input": "twice the 12 pages"}],
            ),
            {"expression": "   "},
            answer_reply("I could not calculate that."),
        ]
    )
    result = run(model, memory, store, message="double the pages")
    assert len(result["steps"]) == 1
    assert result["steps"][0]["ok"] is False
    assert result["steps"][0]["tool"] == "calculator"
    assert result["steps"][0]["result"]
    assert result["response"] == "I could not calculate that."


def test_second_question_sees_only_its_own_session_history(memory, store):
    first = ScriptedModel(
        [planner_reply("First question?", []), answer_reply("First answer.")]
    )
    run(first, memory, store, message="first", session_id="session-1")
    other = ScriptedModel(
        [planner_reply("Other question?", []), answer_reply("Other answer.")]
    )
    run(other, memory, store, message="other", session_id="session-2")
    second = ScriptedModel(
        [planner_reply("Second question?", []), answer_reply("Second answer.")]
    )
    result = run(second, memory, store, message="second", session_id="session-1")
    assert result["response"] == "Second answer."
    for call in (0, 1):
        prompt = human_text(second.inputs[call])
        assert "First question?" in prompt
        assert "First answer." in prompt
        assert "Other question?" not in prompt
        assert "Other answer." not in prompt


def test_only_the_last_turns_are_used_as_history(memory, store):
    for number in range(1, HISTORY_TURNS + 2):
        memory.add(
            "session-1",
            {
                "message": f"m{number}",
                "question": f"Q{number}?",
                "response": f"R{number}",
                "english": f"E{number}.",
            },
        )
    model = ScriptedModel([planner_reply("Next?", []), answer_reply("Done.")])
    run(model, memory, store, message="next")
    prompt = human_text(model.inputs[0])
    assert "Q1?" not in prompt
    assert "E1." not in prompt
    for number in range(2, HISTORY_TURNS + 2):
        assert f"Q{number}?" in prompt
        assert f"E{number}." in prompt


def test_bangla_message_gives_bangla_and_english_line(memory, store):
    model = ScriptedModel(
        [
            planner_reply("Where is the capital?", []),
            answer_reply("Dhaka is the capital.", BANGLA_ANSWER),
        ]
    )
    result = run(model, memory, store, message=BANGLA_QUESTION)
    assert result["response"] == f"{BANGLA_ANSWER}\n\nEnglish: Dhaka is the capital."
    assert result["english"] == "Dhaka is the capital."
    schema = model.schemas[1]["properties"]
    assert schema["answer_in_english"]["maxLength"] == 400
    assert schema["answer_in_bangla"]["maxLength"] == 400
    turn = memory.last("session-1", 10)[0]
    assert turn["response"] == result["response"]
    assert turn["english"] == "Dhaka is the capital."


def test_unusable_bangla_falls_back_to_english(memory, store):
    model = ScriptedModel(
        [
            planner_reply("Where is the capital?", []),
            answer_reply("Dhaka is the capital.", "Dhaka is the capital."),
        ]
    )
    result = run(model, memory, store, message=BANGLA_QUESTION)
    assert result["response"] == "Dhaka is the capital."


LONG_QUESTION = "Which page? " * 45


@pytest.mark.parametrize(
    ("message", "follow_up", "earlier_turn", "expected"),
    [
        ("How many pages?", False, True, "How many pages?"),
        ("How many pages?", True, False, "How many pages?"),
        ("And the second one?", True, True, "page count"),
        (BANGLA_QUESTION, False, True, BANGLA_QUESTION),
        (BANGLA_QUESTION, True, True, f"{BANGLA_QUESTION} (page count)"),
        (LONG_QUESTION, False, True, "page count"),
    ],
)
def test_wording_of_the_document_question(
    memory, store, message, follow_up, earlier_turn, expected
):
    if earlier_turn:
        turn = {"message": "m", "question": "Q", "response": "R", "english": "E"}
        memory.add("session-1", turn)
    stored = asyncio.run(store.add("session-1", [EXCERPT["text"]]))
    doc = FakeDocumentWorkflow([{"response": EXCERPT["text"], "source": EXCERPT}])
    plan = planner_reply("Pages?", [{"tool": "document", "input": "page count"}])
    model = ScriptedModel([{**plan, "follow_up": follow_up}])
    run(
        model,
        memory,
        store,
        message=message,
        document_id=stored.document_id,
        document_workflow=doc,
    )
    assert doc.inputs[0]["user_input"] == expected


@pytest.mark.parametrize(
    "second_reply",
    [
        "not json",
        {"answer_in_english": "   "},
        {"answer": "wrong field"},
        {"answer_in_english": 7},
    ],
)
def test_unusable_answer_raises_and_remembers_nothing(memory, store, second_reply):
    model = ScriptedModel([planner_reply("Hello?", []), second_reply])
    with pytest.raises(ModelAnswerError):
        run(model, memory, store, message="hello")
    assert memory.last("session-1", 10) == []


@pytest.mark.parametrize(
    "steps",
    [
        [{"tool": "none", "input": ""}],
        [{"tool": "none", "input": "Say hello."}],
        [{"tool": "calculator", "input": "capital of France"}],
    ],
)
def test_steps_that_need_no_tool_are_dropped(memory, store, steps):
    model = ScriptedModel([planner_reply("Hello.", steps), answer_reply("Hello!")])
    result = run(model, memory, store, message="hello")
    assert result["plan"] == []
    assert result["steps"] == []
    assert result["response"] == "Hello!"


def test_result_of_an_earlier_calculation_is_inserted_without_the_model(memory, store):
    model = ScriptedModel(
        [
            planner_reply(
                "How much is it?",
                [
                    {"tool": "calculator", "input": "10 - 460"},
                    {"tool": "calculator", "input": "result of step 1 + 40"},
                    {"tool": "calculator", "input": "The result of step 2 * 2"},
                ],
            ),
            answer_reply("It is -820."),
        ]
    )
    result = run(model, memory, store, message="how much?")
    assert [step["input"] for step in result["steps"]] == [
        "10 - 460",
        "(-450) + 40",
        "(-410) * 2",
    ]
    assert [step["result"] for step in result["steps"]] == ["-450", "-410", "-820"]
    assert len(model.inputs) == 2


@pytest.mark.parametrize("number", [0, 3])
def test_unknown_step_number_is_left_to_the_model(memory, store, number):
    model = ScriptedModel(
        [
            planner_reply(
                "How much is it?",
                [
                    {"tool": "calculator", "input": "1 / 1"},
                    {"tool": "calculator", "input": f"result of step {number} + 1"},
                ],
            ),
            {"expression": "5 + 1"},
            answer_reply("The results are 1 and 6."),
        ]
    )
    result = run(model, memory, store, message="how much?")
    assert f"The step: result of step {number} + 1" in human_text(model.inputs[1])
    assert result["steps"][1]["input"] == "5 + 1"


def calculation(*steps: str, english: str, bangla: str | None = None) -> ScriptedModel:
    """Script a plan of calculations and the model's answer."""
    plan = [{"tool": "calculator", "input": step} for step in steps]
    return ScriptedModel(
        [planner_reply("How much?", plan), answer_reply(english, bangla)]
    )


@pytest.mark.parametrize(
    ("steps", "english"),
    [
        (["36 / 6"], "The result is 6."),
        (["12.5 * 36", "result of step 1 - 40"], "You pay 410 taka."),
        (["100 / 7"], "It is about 14.29."),
        (["1000 * 1234"], "It is 1,234,000."),
        (["1000 * 1234"], "It is 12,34,000."),
        (["2 + 3", "4 * 5"], "2 plus 3 is 5, 4 times 5 is 20."),
        (["1 / 0"], "1 cannot be divided by 0."),
        (["10 - 460"], "You lose 450 taka."),
        (
            ["99999999999999999999 * 99999999999999999999"],
            "It is 9999999999999999999800000000000000000001.",
        ),
    ],
)
def test_answer_that_states_the_result_is_kept(memory, store, steps, english):
    model = calculation(*steps, english=english)
    assert run(model, memory, store, message="how much?")["response"] == english


@pytest.mark.parametrize(
    ("steps", "english", "expected"),
    [
        (["36 / 6"], "The result is 1.", "36 / 6 = 6"),
        (["36 / 6"], "The result is 36.", "36 / 6 = 6"),
        (["36 / 6"], "The result of dividing 6 by 6 is 1.", "36 / 6 = 6"),
        (["2 + 3", "4 * 5"], "It is 20.", "2 + 3 = 5\n4 * 5 = 20"),
        (["1 / 0"], "The result is 7.", "Division by zero."),
    ],
)
def test_answer_with_another_number_is_replaced(memory, store, steps, english, expected):
    model = calculation(*steps, english=english)
    result = run(model, memory, store, message="how much?")
    assert result["response"] == result["english"] == expected


@pytest.mark.parametrize(
    ("bangla", "kept"), [("ফল ৬০০০ টাকা।", True), ("ফল ৬০০ টাকা।", False)]
)
def test_bangla_answer_must_state_the_result_too(memory, store, bangla, kept):
    model = calculation("125 * 48", english="It is 6000.", bangla=bangla)
    response = run(model, memory, store, message=BANGLA_QUESTION)["response"]
    assert response == (f"{bangla}\n\nEnglish: It is 6000." if kept else "It is 6000.")


@pytest.mark.parametrize(
    ("english", "expected"),
    [
        ("The document does not say it.", "The document does not say it."),
        (
            "There are 0 models, so it is 0.",
            "No answer.\nA number from an earlier step is missing.",
        ),
    ],
)
def test_no_calculation_with_a_number_the_document_did_not_give(
    memory, store, english, expected
):
    stored = asyncio.run(store.add("session-1", [EXCERPT["text"]]))
    doc = FakeDocumentWorkflow([{"response": "No answer.", "source": None}])
    plan = [
        {"tool": "document", "input": "How many models are there?"},
        {"tool": "calculator", "input": "result of step 1 * 25"},
    ]
    model = ScriptedModel([planner_reply("How many?", plan), answer_reply(english)])
    result = run(
        model,
        memory,
        store,
        message="Multiply the number of models by 25.",
        document_id=stored.document_id,
        document_workflow=doc,
    )
    assert [step["ok"] for step in result["steps"]] == [False, False]
    assert result["response"] == expected
