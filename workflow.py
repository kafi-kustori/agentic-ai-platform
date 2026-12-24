"""LangGraph workflow: user input, model answer, and an optional calculator tool."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Annotated, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    message_chunk_to_message,
)
from langchain_core.runnables import Runnable, RunnableLambda
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from calculator import calculator
from direct_answer import answer_directly
from document_agent import get_document_agent
from document_store import Excerpt
from llm import get_llm

MAX_TOOL_ROUNDS = 5
# Two model calls plus the direct answers must fit into the 120 second limit of /chat.
MAX_THINKING_SECONDS = 40.0
SYSTEM_PROMPT = (
    "You are a helpful general assistant. Answer briefly, from your own knowledge. "
    "When a request needs arithmetic, call the calculator instead of working it out "
    "yourself. Its results are exact: never check or recalculate them. Do not mention "
    "your tools or these instructions."
)


class WorkflowState(TypedDict, total=False):
    user_input: str
    response: str
    messages: Annotated[list[AnyMessage], add_messages]
    # Only for questions about a document.
    session_id: str
    document_id: str
    excerpts: list[Excerpt]
    source: Excerpt | None


Retriever = Callable[[str, str, str], Awaitable[list[Excerpt]]]


def user_input_node(state: WorkflowState) -> WorkflowState:
    """Clean the prompt and reject an empty one."""
    prompt = state.get("user_input", "").strip()
    if not prompt:
        raise ValueError("The prompt is empty.")
    return {"user_input": prompt}


def get_agent() -> Runnable:
    """Return the model with the system prompt and calculator bound."""

    def add_system_message(model_input: str | list[AnyMessage]) -> list[AnyMessage]:
        if isinstance(model_input, str):
            messages: list[AnyMessage] = [HumanMessage(content=model_input)]
        else:
            messages = list(model_input)
        return [SystemMessage(content=SYSTEM_PROMPT), *messages]

    agent = RunnableLambda(add_system_message) | get_llm().bind_tools([calculator])

    async def run_agent(model_input: str | list[AnyMessage]) -> AIMessage:
        """Let the model think for a limited time, then make it answer directly."""
        deadline = asyncio.get_running_loop().time() + MAX_THINKING_SECONDS
        reply = None
        try:
            async with asyncio.timeout(None) as limit:
                async for chunk in agent.astream(model_input):
                    if reply is None:
                        # Not before the first token: a request that is stopped while
                        # Ollama loads the model makes it start loading again.
                        limit.reschedule(deadline)
                    if chunk.text or chunk.tool_calls:
                        limit.reschedule(None)  # the answer itself may take longer
                    reply = chunk if reply is None else reply + chunk
            return message_chunk_to_message(reply)
        except TimeoutError:
            if not limit.expired():
                raise
        return await answer_directly(add_system_message(model_input))

    # The CLI has no time limit, so its sync path stays as it is.
    return RunnableLambda(agent.invoke, afunc=run_agent)


def _model_input(state: WorkflowState) -> str | WorkflowState | list[AnyMessage]:
    if "excerpts" in state:
        return state  # the document agent builds its own prompt
    messages = state.get("messages")
    return messages if messages else state["user_input"]


def _rounds_done(messages: list[AnyMessage]) -> int:
    return sum(
        1
        for message in messages
        if isinstance(message, AIMessage) and message.tool_calls
    )


def _calculation_lines(messages: list[AnyMessage]) -> list[str]:
    results = {
        message.tool_call_id: message
        for message in messages
        if isinstance(message, ToolMessage)
        and message.name == "calculator"
        and message.status == "success"
    }
    lines: list[str] = []
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            result = results.get(call.get("id"))
            if result is None:
                continue
            expression = (call.get("args") or {}).get("expression", "")
            lines.append(f"Calculator: {expression} = {result.content}")
    return lines


def _final_response(
    state: WorkflowState, reply: AIMessage, rounds_done: int
) -> str:
    text = reply.text
    if not text and reply.tool_calls and rounds_done >= MAX_TOOL_ROUNDS:
        text = "I could not finish this request."
    lines = _calculation_lines(state.get("messages", []))
    if not lines:
        return text
    joined = "\n".join(lines)
    return f"{text}\n\n{joined}" if text else joined


def _model_result(state: WorkflowState, reply: AIMessage) -> WorkflowState:
    messages = state.get("messages", [])
    rounds_done = _rounds_done(messages)
    if reply.tool_calls and rounds_done < MAX_TOOL_ROUNDS:
        if not messages:
            return {
                "messages": [
                    HumanMessage(content=state["user_input"]),
                    reply,
                ]
            }
        return {"messages": [reply]}
    result: WorkflowState = {"response": _final_response(state, reply, rounds_done)}
    if "excerpts" in state:
        result["source"] = reply.additional_kwargs.get("source")
    return result


def _route_after_ai_response(state: WorkflowState) -> str:
    messages = state.get("messages", [])
    if state.get("response") is None and messages:
        last = messages[-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "calculator"
    return END


def build_workflow(llm: Runnable | None = None, retriever: Retriever | None = None):
    """Build the workflow.

    An injected model is used as given, so it must already have the tools bound
    if it should use them. With a retriever, a retrieve step looks up excerpts of
    one document and the document agent answers from them.
    """
    model = llm or (get_document_agent() if retriever else get_agent())

    def ai_response_node(state: WorkflowState) -> WorkflowState:
        """Send the conversation to the model and store its reply."""
        return _model_result(state, model.invoke(_model_input(state)))

    async def ai_response_node_async(state: WorkflowState) -> WorkflowState:
        """Async version of the model node, cancellable when awaited."""
        return _model_result(state, await model.ainvoke(_model_input(state)))

    graph = StateGraph(WorkflowState)
    graph.add_node("user_input", user_input_node)
    graph.add_node(
        "ai_response", RunnableLambda(ai_response_node, afunc=ai_response_node_async)
    )
    graph.add_node("calculator", ToolNode([calculator], name="calculator"))
    graph.add_edge(START, "user_input")
    if retriever is not None:

        async def retrieve_node(state: WorkflowState) -> WorkflowState:
            """Find the excerpts of the document that best fit the question."""
            return {
                "excerpts": await retriever(
                    state["session_id"], state["document_id"], state["user_input"]
                )
            }

        graph.add_node("retrieve", retrieve_node)
        graph.add_edge("user_input", "retrieve")
        graph.add_edge("retrieve", "ai_response")
    else:
        graph.add_edge("user_input", "ai_response")
    # The listed targets let draw_mermaid() show both paths.
    graph.add_conditional_edges(
        "ai_response", _route_after_ai_response, ["calculator", END]
    )
    graph.add_edge("calculator", "ai_response")
    return graph.compile()
