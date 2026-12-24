"""Answers a chat prompt without thinking, for when qwen3:4b thinks for too long."""

import json
import uuid
from functools import lru_cache
from typing import Any

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_ollama import ChatOllama

from document_agent import (
    _CALCULATION,
    _is_usable_bangla,
    _language,
    get_document_llm,
)

_FIELD_PROMPTS = {
    "expression": (
        'expression: the calculation the calculator has to do, for example '
        '"3 * 20 + 5", or empty if the request needs no arithmetic.'
    ),
    "answer_in_english": "answer_in_english: your answer to the user in English.",
    "answer_in_bangla": "answer_in_bangla: the same answer in simple Bangla.",
}
_UNUSABLE = "The model gave an unusable direct answer."


@lru_cache(maxsize=1)
def _get_model() -> ChatOllama:
    """Create the model once, because that stops the whole API for half a second."""
    return get_document_llm()


def _parse(text: str, names: list[str]) -> dict[str, str]:
    """Return the requested string fields of the reply, or raise TimeoutError."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # The API turns this into its 504 answer.
        raise TimeoutError(_UNUSABLE) from None
    if not isinstance(data, dict) or any(
        not isinstance(data.get(name), str) for name in names
    ):
        raise TimeoutError(_UNUSABLE)
    return {name: data[name] for name in names}


async def answer_directly(messages: list[AnyMessage]) -> AIMessage:
    """Ask the model for JSON fields directly, skipping the thinking step."""
    question = next(m.text for m in messages if isinstance(m, HumanMessage))
    language = _language(question)
    calculated = isinstance(messages[-1], ToolMessage)
    fields: dict[str, dict[str, Any]] = {}
    if not calculated:
        fields["expression"] = {"type": "string", "maxLength": 100}
    fields["answer_in_english"] = {
        "type": "string",
        "maxLength": 400 if language == "Bangla" else 1200,
    }
    if language == "Bangla":
        fields["answer_in_bangla"] = {"type": "string", "maxLength": 400}
    schema = {"type": "object", "properties": fields, "required": list(fields)}
    instructions = "\n".join(_FIELD_PROMPTS[name] for name in fields)
    system = SystemMessage(
        content=f"{messages[0].text}\nReply as JSON with these fields:\n{instructions}"
    )
    # English comes first even for a Bangla question: the model knows more in English.
    # A closed thinking block plus the JSON schema makes qwen3:4b answer directly.
    reply = await _get_model().ainvoke(
        [system, *messages[1:], AIMessage(content="<think>\n\n</think>\n\n")],
        format=schema,
    )
    data = _parse(reply.text, list(fields))
    if "expression" in data and _CALCULATION.search(data["expression"]):
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "calculator",
                    "args": {"expression": data["expression"]},
                    "id": uuid.uuid4().hex,
                    "type": "tool_call",
                }
            ],
        )
    english = data["answer_in_english"].strip()
    if not english:
        raise TimeoutError(_UNUSABLE)
    bangla = data.get("answer_in_bangla", "").strip()
    if language == "Bangla" and _is_usable_bangla(bangla):
        return AIMessage(content=f"{bangla}\n\nEnglish: {english}")
    return AIMessage(content=english)
