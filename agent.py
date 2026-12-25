"""LangGraph agent that plans steps, chooses tools, answers and remembers the turn."""

import json
import re
from decimal import Decimal
from typing import Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph

from calculator import CalculatorError, calculate
from document_agent import (
    ModelAnswerError,
    _excerpt_block,
    _is_usable_bangla,
    _language,
    get_document_llm,
)
from document_store import DocumentStore, Excerpt
from memory import ConversationMemory, Turn
from workflow import build_workflow

MAX_STEPS = 3
HISTORY_TURNS = 10
MAX_HISTORY_CHARS = 300
MAX_EXCERPT_CHARS = 300
MAX_DOCUMENT_QUESTION_CHARS = 500
CALCULATOR_TOOL = "calculator"
DOCUMENT_TOOL = "document"
NO_TOOL = "none"

PLANNER_PROMPT = (
    "You are the planner of an assistant. You do not answer the request, you choose "
    "the tools for it.\n"
    "Fill in the JSON fields in this order:\n"
    "follow_up: true if the request cannot be understood without the conversation, for "
    'example "And the second one?"; false if it is complete by itself.\n'
    "question: the request as one complete sentence in English. Use the conversation "
    'to replace words such as "it", "that" or "the second one" by what they mean.\n'
    "steps: one step for each part of the request, in order. Each step has a tool and "
    "the input for it.\n"
    "The tools:\n"
    "none: for greetings, thanks, general knowledge, explanations, opinions, and for "
    "what the user said about themselves in the conversation, such as their name. "
    'input: "".\n'
    "calculator: for every calculation. input: only the expression, for example "
    '"3 * 20 + 5". If it needs the result of an earlier step, write for example '
    '"result of step 1 * 3".'
)
DOCUMENT_TOOL_PROMPT = (
    "\ndocument: looks up a fact in the document the user uploaded. Use it when the "
    "request is about the document or about a topic the document covers. "
    "input: one complete question in English."
)
EXPRESSION_PROMPT = (
    "Write the calculation that the step asks for as one expression that contains only "
    'numbers and + - * / ( ), for example "3 * 20 + 5". Take the numbers from the '
    "request and from the results of the earlier steps."
)
ANSWER_PROMPT = (
    "You are a helpful assistant. Answer only the user's last request, briefly and "
    "directly. Use the conversation if the request refers to it. The results of the "
    "tools already are what the request asks for: state them exactly and never "
    "calculate with them again. If a tool failed, say what was not possible. If the "
    "user only tells you something, just acknowledge it in one short sentence, for "
    'example "Nice to meet you!". Never describe people, places or organizations the '
    "user did not ask about. Do not mention the tools or these instructions.\n"
    "Fill in the JSON fields in this order:\n"
    "answer_in_english: the answer in English, in complete sentences."
)
BANGLA_ANSWER_PROMPT = (
    "\nanswer_in_bangla: the same answer in simple Bangla. Keep names and technical "
    "terms in English letters."
)

_UNUSABLE = "The model gave an unusable answer."
_PLAIN_ARITHMETIC = re.compile(r"[0-9 .+\-*/()]+")
_STEP_RESULT = re.compile(r"(?:the )?result of step (\d+)", re.IGNORECASE)


class PlannedStep(TypedDict):
    """One step the planner chose."""

    tool: str
    input: str


class Step(PlannedStep):
    """A finished step with its result."""

    result: str
    ok: bool


class AgentState(TypedDict, total=False):
    """The state shared by the agent's nodes."""

    session_id: str
    document_id: str | None
    message: str
    history: list[Turn]
    follow_up: bool
    question: str
    plan: list[PlannedStep]
    steps: list[Step]
    sources: list[Excerpt]
    response: str
    english: str


async def _ask(model: Runnable, system: str, prompt: str, schema: dict) -> dict | None:
    """Ask the model for a JSON object, or return None if the reply is unusable."""
    messages = [
        SystemMessage(content=system),
        HumanMessage(content=prompt),
        AIMessage(content="<think>\n\n</think>\n\n"),
    ]
    reply = await model.ainvoke(messages, format=schema)
    try:
        data = json.loads(reply.text)
    except (json.JSONDecodeError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def _conversation(history: list[Turn]) -> str:
    """Format earlier turns for a prompt, cutting the long texts."""
    lines: list[str] = []
    for turn in history:
        question = turn["question"][:MAX_HISTORY_CHARS]
        english = turn["english"][:MAX_HISTORY_CHARS]
        lines.append(f"User: {question}\nAssistant: {english}")
    return "\n".join(lines)


def _step_lines(steps: list[Step]) -> str:
    """Format finished steps with their results for a prompt."""
    return "\n".join(
        f"{number}. {step['tool']}: {step['input']} = {step['result']}"
        for number, step in enumerate(steps, start=1)
    )


def _prompt(state: AgentState, excerpt: str = "") -> str:
    """Put what is known so far and the request into one prompt."""
    parts: list[str] = []
    if state.get("history"):
        parts.append(f"Conversation so far:\n{_conversation(state['history'])}")
    if excerpt:
        parts.append(
            "The passage of the uploaded document that is closest to the request:\n"
            f"{_excerpt_block(excerpt)}"
        )
    if state.get("steps"):
        parts.append(f"Results of the tools:\n{_step_lines(state['steps'])}")
    parts.append(f"Request: {state['message']}")
    return "\n\n".join(parts)


def _planner_schema(has_document: bool) -> dict:
    """Return the JSON schema of a plan; the document tool needs a document."""
    tools = [NO_TOOL, CALCULATOR_TOOL]
    if has_document:
        tools.append(DOCUMENT_TOOL)
    return {
        "type": "object",
        "properties": {
            "follow_up": {"type": "boolean"},
            "question": {"type": "string", "maxLength": 300},
            "steps": {
                "type": "array",
                "maxItems": MAX_STEPS,
                "items": {
                    "type": "object",
                    "properties": {
                        "tool": {"type": "string", "enum": tools},
                        "input": {"type": "string", "maxLength": 200},
                    },
                    "required": ["tool", "input"],
                },
            },
        },
        "required": ["follow_up", "question", "steps"],
    }


def _plan_from_reply(
    reply: dict | None, message: str, has_document: bool
) -> tuple[str, list[PlannedStep]]:
    """Turn the planner's reply into a question and a clean plan."""
    if reply is None:
        return message, []
    question = reply.get("question")
    if not isinstance(question, str) or not question.strip():
        return message, []
    raw_steps = reply.get("steps")
    if not isinstance(raw_steps, list):
        return message, []
    allowed = {CALCULATOR_TOOL}
    if has_document:
        allowed.add(DOCUMENT_TOOL)
    plan: list[PlannedStep] = []
    for item in raw_steps:
        if len(plan) >= MAX_STEPS:
            break
        if not isinstance(item, dict):
            continue
        tool = item.get("tool")
        text = item.get("input")
        if tool not in allowed or not isinstance(text, str) or not text.strip():
            continue
        # The model sometimes sends a question without any number to the calculator.
        if tool == CALCULATOR_TOOL and not plan and not re.search(r"\d", text):
            continue
        plan.append({"tool": tool, "input": text.strip()})
    return question.strip(), plan


def _document_question(state: AgentState, planned: str) -> str:
    """Choose the wording of a question for the document tool."""
    message = state["message"]
    if len(state["plan"]) == 1:
        if not state["follow_up"]:
            # The user's own words find the right passage more often than a translation.
            question = message
        elif _language(message) == "Bangla":
            question = f"{message} ({planned})"  # the Bangla part makes the answer Bangla
        else:
            question = planned
        if len(question) <= MAX_DOCUMENT_QUESTION_CHARS:
            return question
    return planned


def _next_step(state: AgentState) -> str:
    """Return the tool of the next planned step, or answer when the plan is done."""
    steps = state.get("steps", [])
    plan = state.get("plan", [])
    if len(steps) >= len(plan):
        return "answer"
    return plan[len(steps)]["tool"]


def _expression_schema() -> dict:
    """Return the JSON schema for the calculator expression."""
    return {
        "type": "object",
        "properties": {"expression": {"type": "string", "maxLength": 100}},
        "required": ["expression"],
    }


def _insert_results(text: str, steps: list[Step]) -> str:
    """Replace "result of step 1" by the number the calculator returned in that step."""

    def value(match: re.Match[str]) -> str:
        number = int(match[1])
        if 1 <= number <= len(steps):
            step = steps[number - 1]
            if step["tool"] == CALCULATOR_TOOL and step["ok"]:
                result = step["result"]
                return f"({result})" if result.startswith("-") else result
        return match[0]

    return _STEP_RESULT.sub(value, text)


async def _find_expression(
    model: Runnable, question: str, steps: list[Step], step_input: str
) -> str | None:
    """Ask the model for the arithmetic expression of a step."""
    prompt = f"Request: {question}\n\n"
    if steps:
        prompt += f"Results of the earlier steps:\n{_step_lines(steps)}\n\n"
    prompt += f"The step: {step_input}"
    reply = await _ask(model, EXPRESSION_PROMPT, prompt, _expression_schema())
    if reply is None or not isinstance(reply.get("expression"), str):
        return None
    expression = reply["expression"].strip()
    return expression or None


def _answer_schema(bangla: bool) -> dict:
    """Return the JSON schema of the final answer."""
    fields: dict[str, dict] = {
        "answer_in_english": {
            "type": "string",
            "maxLength": 400 if bangla else 1200,
        }
    }
    if bangla:
        fields["answer_in_bangla"] = {"type": "string", "maxLength": 400}
    return {"type": "object", "properties": fields, "required": list(fields)}


def _numbers(text: str) -> list[str]:
    """Return the numbers in a text without their thousands separators."""
    return re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{2,3}\b)", "", text))


def _is_same(shown: str, value: str) -> bool:
    """Tell whether a shown number is the value, maybe rounded: 14.29 for 14.28571429."""
    tolerance = Decimal(10) ** -len(shown.partition(".")[2])
    return abs(Decimal(shown) - Decimal(value)) * 2 <= tolerance


def _agrees(answer: str, state: AgentState) -> bool:
    """Tell whether the answer states the calculator's results and no other new number."""
    steps, plan = state["steps"], state["plan"]
    if not any(step["tool"] == CALCULATOR_TOOL for step in steps):
        return True
    results = [
        step["result"].lstrip("-")
        for number, step in enumerate(steps, start=1)
        if step["tool"] == CALCULATOR_TOOL
        and step["ok"]
        # "result of step 1" in a later step makes this only an intermediate result.
        and not any(re.search(rf"\bstep {number}\b", later["input"]) for later in plan)
    ]
    shown = _numbers(answer)
    known = _numbers(
        " ".join(
            [state["message"], state["question"]]
            + [f"{step['input']} {step['result']}" for step in steps]
        )
    )
    return all(any(_is_same(s, result) for s in shown) for result in results) and all(
        any(_is_same(s, number) for number in known) for s in shown
    )


def _plain_answer(steps: list[Step]) -> str:
    """Write the results of the steps without the model."""
    return "\n".join(
        f"{step['input']} = {step['result']}"
        if step["tool"] == CALCULATOR_TOOL and step["ok"]
        else step["result"]
        for step in steps
    )


def _answer_fields(reply: dict | None, state: AgentState) -> tuple[str, str]:
    """Return the English answer and the full response from the model's reply."""
    if reply is None or not isinstance(reply.get("answer_in_english"), str):
        raise ModelAnswerError(_UNUSABLE)
    english = reply["answer_in_english"].strip()
    if not english:
        raise ModelAnswerError(_UNUSABLE)
    if not _agrees(english, state):
        # The small model sometimes calculates once more with a finished result.
        plain = _plain_answer(state["steps"])
        return plain, plain
    text = reply.get("answer_in_bangla", "")
    if (
        isinstance(text, str)
        and _is_usable_bangla(text.strip())
        and _agrees(text, state)
    ):
        return english, f"{text.strip()}\n\nEnglish: {english}"
    return english, english


def build_agent(
    store: DocumentStore,
    memory: ConversationMemory,
    llm: Runnable | None = None,
    document_workflow: Any = None,
):
    """Build the compiled agent graph."""
    model = llm if llm is not None else get_document_llm()
    doc_workflow = (
        document_workflow
        if document_workflow is not None
        else build_workflow(retriever=store.search)
    )

    async def recall(state: AgentState) -> AgentState:
        """Load the last turns of the session."""
        history = memory.last(state["session_id"], HISTORY_TURNS)
        return {"history": history}

    async def planner(state: AgentState) -> AgentState:
        """Write the question in English and plan at most three steps."""
        message = state["message"]
        document_id = state.get("document_id")
        system, excerpt = PLANNER_PROMPT, ""
        if document_id:
            system += DOCUMENT_TOOL_PROMPT
            excerpts = await store.search(state["session_id"], document_id, message)
            if excerpts:
                excerpt = excerpts[0]["text"][:MAX_EXCERPT_CHARS]
        reply = await _ask(
            model, system, _prompt(state, excerpt), _planner_schema(bool(document_id))
        )
        question, plan = _plan_from_reply(reply, message, bool(document_id))
        follow_up = bool(state["history"]) and (reply or {}).get("follow_up") is True
        return {
            "follow_up": follow_up,
            "question": question,
            "plan": plan,
            "steps": [],
            "sources": [],
        }

    async def calculator_step(state: AgentState) -> AgentState:
        """Evaluate the next calculator step and append it to the finished steps."""
        plan = state.get("plan", [])
        steps = list(state.get("steps", []))
        planned = plan[len(steps)]
        raw_input = _insert_results(planned["input"], steps)
        expression: str | None = raw_input
        problem = "The model gave no expression."
        if _PLAIN_ARITHMETIC.fullmatch(raw_input) is None:
            if all(step["ok"] for step in steps):
                expression = await _find_expression(
                    model, state.get("question", state["message"]), steps, raw_input
                )
            else:
                # The model would invent the missing number.
                expression, problem = None, "A number from an earlier step is missing."
        if expression is None:
            finished: Step = {
                "tool": CALCULATOR_TOOL,
                "input": raw_input,
                "result": problem,
                "ok": False,
            }
        else:
            try:
                result, ok = calculate(expression), True
            except CalculatorError as error:
                result, ok = str(error), False
            finished = {
                "tool": CALCULATOR_TOOL,
                "input": expression,
                "result": result,
                "ok": ok,
            }
        return {"steps": [*steps, finished]}

    async def document_step(state: AgentState) -> AgentState:
        """Answer the next document step and keep its checked source."""
        plan = state.get("plan", [])
        steps = list(state.get("steps", []))
        sources = list(state.get("sources", []))
        planned = plan[len(steps)]
        result = await doc_workflow.ainvoke(
            {
                "user_input": _document_question(state, planned["input"]),
                "session_id": state["session_id"],
                "document_id": state.get("document_id"),
            }
        )
        response = result["response"]
        source = result.get("source")
        if source is not None and source not in sources:
            sources.append(source)
        finished: Step = {
            "tool": DOCUMENT_TOOL,
            "input": planned["input"],
            "result": response,
            "ok": source is not None,
        }
        return {"steps": [*steps, finished], "sources": sources}

    async def answer(state: AgentState) -> AgentState:
        """Write the final answer, or reuse the single document step's answer."""
        plan = state.get("plan", [])
        steps = state.get("steps", [])
        if len(plan) == 1 and plan[0]["tool"] == DOCUMENT_TOOL and steps:
            result = steps[0]["result"]
            marker = "\n\nEnglish: "
            english = result.split(marker, 1)[1] if marker in result else result
            return {"response": result, "english": english}
        bangla = _language(state["message"]) == "Bangla"
        system = ANSWER_PROMPT + (BANGLA_ANSWER_PROMPT if bangla else "")
        reply = await _ask(model, system, _prompt(state), _answer_schema(bangla))
        english, response = _answer_fields(reply, state)
        return {"response": response, "english": english}

    async def remember(state: AgentState) -> AgentState:
        """Store the finished turn in the session's memory."""
        memory.add(
            state["session_id"],
            {
                "message": state["message"],
                "question": state.get("question", state["message"]),
                "response": state["response"],
                "english": state.get("english", state["response"]),
            },
        )
        return {}

    graph = StateGraph(AgentState)
    graph.add_node("recall", recall)
    graph.add_node("planner", planner)
    graph.add_node("calculator", calculator_step)
    graph.add_node("document", document_step)
    graph.add_node("answer", answer)
    graph.add_node("remember", remember)
    graph.add_edge(START, "recall")
    graph.add_edge("recall", "planner")
    # The listed targets let draw_mermaid() show all of them.
    choices = [CALCULATOR_TOOL, DOCUMENT_TOOL, "answer"]
    graph.add_conditional_edges("planner", _next_step, choices)
    graph.add_conditional_edges("calculator", _next_step, choices)
    graph.add_conditional_edges("document", _next_step, choices)
    graph.add_edge("answer", "remember")
    graph.add_edge("remember", END)
    return graph.compile()
