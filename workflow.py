"""Basic LangGraph workflow: START -> user_input -> ai_response -> END."""

from typing import TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph

from llm import get_llm


class WorkflowState(TypedDict, total=False):
    user_input: str
    response: str


def user_input_node(state: WorkflowState) -> WorkflowState:
    """Clean the prompt and reject an empty one."""
    prompt = state.get("user_input", "").strip()
    if not prompt:
        raise ValueError("The prompt is empty.")
    return {"user_input": prompt}


def build_workflow(llm: BaseChatModel | None = None):
    model = llm or get_llm()

    def ai_response_node(state: WorkflowState) -> WorkflowState:
        """Send the prompt to the model and store its answer."""
        return {"response": model.invoke(state["user_input"]).text}

    async def ai_response_node_async(state: WorkflowState) -> WorkflowState:
        """Async version of the model node, cancellable when awaited."""
        return {"response": (await model.ainvoke(state["user_input"])).text}

    graph = StateGraph(WorkflowState)
    graph.add_node("user_input", user_input_node)
    graph.add_node(
        "ai_response", RunnableLambda(ai_response_node, afunc=ai_response_node_async)
    )
    graph.add_edge(START, "user_input")
    graph.add_edge("user_input", "ai_response")
    graph.add_edge("ai_response", END)
    return graph.compile()
