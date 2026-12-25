"""FastAPI backend for the LangGraph workflow."""

import asyncio
import math
import os
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

import httpx
import ollama
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    Header,
    HTTPException,
    UploadFile,
)
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, field_validator
from starlette.datastructures import Headers
from starlette.formparsers import MultiPartParser
from starlette.types import ASGIApp, Receive, Scope, Send

from agent import build_agent
from document_agent import ModelAnswerError, preload_model
from document_store import DocumentStore, TooMuchTextError, get_embeddings
from memory import ConversationMemory
from pdf_reader import (
    MAX_PDF_BYTES,
    NotAPdfError,
    PdfError,
    PdfTooLargeError,
    extract_pages,
)
from workflow import build_workflow

DEFAULT_MODEL_TIMEOUT_SECONDS = 120.0
UPLOAD_TIMEOUT_SECONDS = 300.0
MAX_UPLOAD_BYTES = MAX_PDF_BYTES + 64 * 1024  # the PDF plus the form around it
MAX_QUESTION_CHARS = 500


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


# Keep uploads in memory; above this size Starlette would write them to a
# temporary file.
MultiPartParser.spool_max_size = MAX_UPLOAD_BYTES

SESSION_HEADER = Header(
    pattern=r"^[A-Za-z0-9_-]{43}$", description="The session_id from the first upload"
)


class UploadLimit:
    """Reject document uploads that are too large before the body is read.

    FastAPI reads the whole body before it runs dependencies, so the size has to
    be checked in a middleware.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        app = self.app
        if (
            scope["type"] == "http"
            and scope["method"] == "POST"
            and scope["path"] == "/documents"
        ):
            headers = Headers(scope=scope)
            length = headers.get("content-length", "")
            if "transfer-encoding" in headers or not length.isdecimal():
                app = JSONResponse(
                    {"detail": "The upload needs a Content-Length header."}, 411
                )
            elif int(length) > MAX_UPLOAD_BYTES:
                megabytes = MAX_PDF_BYTES // (1024 * 1024)
                app = JSONResponse(
                    {"detail": f"The PDF is larger than {megabytes} MB."}, 413
                )
        await app(scope, receive, send)


app.add_middleware(UploadLimit)


@lru_cache(maxsize=1)
def get_store() -> DocumentStore:
    """Open the document store once and reuse it."""
    return DocumentStore(get_embeddings())


@lru_cache(maxsize=1)
def get_document_workflow() -> Any:
    """Build the document workflow once and reuse it."""
    return build_workflow(retriever=get_store().search)


@asynccontextmanager
async def ollama_errors(seconds: float) -> AsyncIterator[None]:
    """Run Ollama calls with a deadline and turn their errors into clean HTTP errors."""
    try:
        async with asyncio.timeout(seconds):
            yield
    except (httpx.ConnectError, ConnectionError):
        raise HTTPException(
            status_code=503,
            detail="Cannot reach Ollama. Make sure it is running.",
        ) from None
    except (TimeoutError, httpx.TimeoutException):
        raise HTTPException(
            status_code=504,
            detail=(
                "The model did not respond in time. "
                "Try again, or use a shorter question or PDF."
            ),
        ) from None
    except ollama.ResponseError:
        raise HTTPException(
            status_code=502,
            detail="Ollama returned an error. Check that both models are installed.",
        ) from None
    except ModelAnswerError:
        raise HTTPException(
            status_code=502,
            detail="The model gave an unusable answer. Try asking in another way.",
        ) from None
    except httpx.TransportError:
        raise HTTPException(
            status_code=503,
            detail="The connection to Ollama was interrupted.",
        ) from None


class DocumentCreated(BaseModel):
    """Ids and size of a stored document."""

    session_id: str
    document_id: str
    pages: int
    chunks: int


class QuestionRequest(BaseModel):
    """Question about a stored document."""

    question: str

    @field_validator("question")
    @classmethod
    def check_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be empty")
        if len(value) > MAX_QUESTION_CHARS:
            raise ValueError(
                f"question must be at most {MAX_QUESTION_CHARS} characters"
            )
        return value


class Source(BaseModel):
    """The sentence the answer came from."""

    page: int
    text: str


class DocumentAnswer(BaseModel):
    """Answer about a document with its checked source."""

    response: str
    found: bool
    sources: list[Source]


@app.post("/documents", status_code=201)
async def upload_document(
    file: UploadFile,
    background_tasks: BackgroundTasks,
    store: Annotated[DocumentStore, Depends(get_store)],
    x_session_id: Annotated[str | None, SESSION_HEADER] = None,
) -> DocumentCreated:
    """Read a PDF, store its text, and warm up the model."""
    data = await file.read()
    session_id = x_session_id or secrets.token_urlsafe(32)
    try:
        pages = await asyncio.to_thread(extract_pages, data)
    except NotAPdfError as error:
        raise HTTPException(status_code=415, detail=str(error)) from None
    except PdfTooLargeError as error:
        raise HTTPException(status_code=413, detail=str(error)) from None
    except PdfError as error:
        raise HTTPException(status_code=422, detail=str(error)) from None
    try:
        async with ollama_errors(UPLOAD_TIMEOUT_SECONDS):
            stored = await store.add(session_id, pages)
    except TooMuchTextError as error:
        raise HTTPException(status_code=422, detail=str(error)) from None
    background_tasks.add_task(preload_model)
    return DocumentCreated(
        session_id=session_id,
        document_id=stored.document_id,
        pages=stored.pages,
        chunks=stored.chunks,
    )


@app.post("/documents/{document_id}/ask")
async def ask_document(
    document_id: str,
    request: QuestionRequest,
    store: Annotated[DocumentStore, Depends(get_store)],
    workflow: Annotated[Any, Depends(get_document_workflow)],
    x_session_id: Annotated[str, SESSION_HEADER],
) -> DocumentAnswer:
    """Answer a question from a stored document of the session."""
    if not store.has(x_session_id, document_id):
        raise HTTPException(status_code=404, detail="Document not found in this session.")
    state = {
        "user_input": request.question,
        "session_id": x_session_id,
        "document_id": document_id,
    }
    async with ollama_errors(MODEL_TIMEOUT_SECONDS):
        result = await workflow.ainvoke(state)
    source = result.get("source")
    return DocumentAnswer(
        response=result["response"],
        found=source is not None,
        sources=[Source(page=source["page"], text=source["text"])] if source else [],
    )


@app.delete("/documents/{document_id}", status_code=204)
async def delete_document(
    document_id: str,
    store: Annotated[DocumentStore, Depends(get_store)],
    x_session_id: Annotated[str, SESSION_HEADER],
) -> None:
    """Delete a document of the session."""
    if not store.delete(x_session_id, document_id):
        raise HTTPException(status_code=404, detail="Document not found in this session.")


MAX_MESSAGE_CHARS = 1000
CONVERSATION_TURNS = 50


@lru_cache(maxsize=1)
def get_memory() -> ConversationMemory:
    """Open the conversation memory once and reuse it."""
    return ConversationMemory()


@lru_cache(maxsize=1)
def get_agent_workflow() -> Any:
    """Build the agent graph once and reuse it."""
    return build_agent(get_store(), get_memory())


class AgentRequest(BaseModel):
    """User message for the agent."""

    message: str
    document_id: str | None = None

    @field_validator("message")
    @classmethod
    def check_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message must not be empty")
        if len(value) > MAX_MESSAGE_CHARS:
            raise ValueError(
                f"message must be at most {MAX_MESSAGE_CHARS} characters"
            )
        return value


class AgentStep(BaseModel):
    """One finished step of the agent."""

    tool: str
    input: str
    result: str
    ok: bool


class AgentReply(BaseModel):
    """The agent's answer with its steps and checked sources."""

    session_id: str
    response: str
    steps: list[AgentStep]
    sources: list[Source]


@app.post("/agent")
async def run_agent(
    request: AgentRequest,
    store: Annotated[DocumentStore, Depends(get_store)],
    workflow: Annotated[Any, Depends(get_agent_workflow)],
    x_session_id: Annotated[str | None, SESSION_HEADER] = None,
) -> AgentReply:
    """Plan, run the steps and answer one request, remembering the turn."""
    session_id = x_session_id or secrets.token_urlsafe(32)
    if request.document_id is not None and not store.has(
        session_id, request.document_id
    ):
        raise HTTPException(
            status_code=404, detail="Document not found in this session."
        )
    state = {
        "session_id": session_id,
        "document_id": request.document_id,
        "message": request.message,
    }
    async with ollama_errors(MODEL_TIMEOUT_SECONDS):
        result = await workflow.ainvoke(state)
    return AgentReply(
        session_id=session_id,
        response=result["response"],
        steps=[
            AgentStep(
                tool=step["tool"],
                input=step["input"],
                result=step["result"],
                ok=step["ok"],
            )
            for step in result.get("steps", [])
        ],
        sources=[
            Source(page=source["page"], text=source["text"])
            for source in result.get("sources", [])
        ],
    )


@app.get("/conversation")
def get_conversation(
    memory: Annotated[ConversationMemory, Depends(get_memory)],
    x_session_id: Annotated[str, SESSION_HEADER],
) -> dict[str, list[dict[str, str]]]:
    """Return the last turns of the session, oldest first."""
    turns = memory.last(x_session_id, CONVERSATION_TURNS)
    return {
        "turns": [
            {"message": turn["message"], "response": turn["response"]}
            for turn in turns
        ]
    }


@app.delete("/conversation", status_code=204)
def clear_conversation(
    memory: Annotated[ConversationMemory, Depends(get_memory)],
    x_session_id: Annotated[str, SESSION_HEADER],
) -> None:
    """Clear the stored turns of the session."""
    memory.clear(x_session_id)


PAGE_PATH = Path(__file__).resolve().parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
def web_page() -> FileResponse:
    """Serve the web page."""
    # no-cache: the browser asks again after an update instead of showing the old page.
    return FileResponse(PAGE_PATH, headers={"Cache-Control": "no-cache"})
