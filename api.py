"""FastAPI backend for the LangGraph workflow."""

from functools import lru_cache
from typing import Annotated, Any

import httpx
import ollama
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, field_validator

from workflow import build_workflow

app = FastAPI(title="Intelligent Agentic AI Platform")


class ChatRequest(BaseModel):
    """User prompt for the workflow."""

    prompt: str

    @field_validator("prompt")
    @classmethod
    def strip_prompt(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("prompt must not be empty")
        return value


class ChatResponse(BaseModel):
    """Model answer."""

    response: str


@lru_cache(maxsize=1)
def get_workflow() -> Any:
    """Build the compiled workflow once and reuse it."""
    return build_workflow()


@app.get("/health")
def health() -> dict[str, str]:
    """Report that the API is running."""
    return {"status": "ok"}


@app.post("/chat")
def chat(
    request: ChatRequest,
    workflow: Annotated[Any, Depends(get_workflow)],
) -> ChatResponse:
    """Run the prompt through the workflow and return the answer."""
    try:
        result = workflow.invoke({"user_input": request.prompt})
    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail="Cannot reach Ollama. Make sure it is running.",
        )
    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504,
            detail="The model request timed out.",
        )
    except ollama.ResponseError:
        raise HTTPException(
            status_code=502,
            detail="Ollama returned an error. Check that the model is installed.",
        )
    except httpx.TransportError:
        raise HTTPException(
            status_code=503,
            detail="The connection to Ollama was interrupted.",
        )
    return ChatResponse(response=result["response"])
