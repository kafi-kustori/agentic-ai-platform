"""FastAPI backend for the LangGraph workflow."""

import asyncio
import math
import os
from functools import lru_cache
from typing import Annotated, Any

import httpx
import ollama
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, field_validator

from workflow import build_workflow

DEFAULT_MODEL_TIMEOUT_SECONDS = 120.0


def get_model_timeout_seconds() -> float:
    """Read MODEL_TIMEOUT_SECONDS from the environment, defaulting to 120 s."""
    raw = os.environ.get("MODEL_TIMEOUT_SECONDS", "").strip()
    if not raw:
        return DEFAULT_MODEL_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(
            f"MODEL_TIMEOUT_SECONDS must be a positive number of seconds, got {raw!r}"
        ) from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            f"MODEL_TIMEOUT_SECONDS must be a positive number of seconds, got {raw!r}"
        )
    return value


MODEL_TIMEOUT_SECONDS = get_model_timeout_seconds()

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
async def chat(
    request: ChatRequest,
    workflow: Annotated[Any, Depends(get_workflow)],
) -> ChatResponse:
    """Run the prompt through the workflow and return the answer."""
    try:
        async with asyncio.timeout(MODEL_TIMEOUT_SECONDS):
            result = await workflow.ainvoke({"user_input": request.prompt})
    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail="Cannot reach Ollama. Make sure it is running.",
        )
    except (TimeoutError, httpx.TimeoutException):
        raise HTTPException(
            status_code=504,
            detail=(
                "The model did not respond in time. "
                "Try a shorter prompt or raise MODEL_TIMEOUT_SECONDS."
            ),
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
