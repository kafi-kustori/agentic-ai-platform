"""SQLite storage for document chunks and their embeddings."""

import heapq
import math
import sqlite3
import uuid
from array import array
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings

from llm import OLLAMA_URL
from pdf_reader import split_page

EMBEDDING_MODEL = "embeddinggemma:300m-qat-q8_0"
DATABASE_PATH = Path(__file__).resolve().parent / "data" / "documents.db"
MAX_CHUNKS = 400
TOP_K = 4
BATCH_SIZE = 16
KEEP_ALIVE_SECONDS = 1800

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    pages INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS chunks (
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    page INTEGER NOT NULL,
    text TEXT NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (document_id, position)
);
"""


class Excerpt(TypedDict):
    """A stored piece of one page."""

    page: int
    text: str


@dataclass(frozen=True)
class StoredDocument:
    """What was stored for one upload."""

    document_id: str
    pages: int
    chunks: int


class TooMuchTextError(ValueError):
    """The document has more text than the limit. The message can be shown to the user."""


def get_embeddings() -> OllamaEmbeddings:
    """Return the local embedding model."""
    return OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_URL,
        # num_gpu=0 keeps only this small model on the CPU, so it does not push
        # qwen3 out of the 4 GB of VRAM.
        num_gpu=0,
        keep_alive=KEEP_ALIVE_SECONDS,
    )


class DocumentStore:
    """Documents of all sessions. Every method only sees the given session's documents."""

    def __init__(self, embeddings: Embeddings, path: Path = DATABASE_PATH) -> None:
        self._embeddings = embeddings
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection:
            with connection:
                connection.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._path)
        connection.execute("PRAGMA foreign_keys = ON")
        # Deleted text is overwritten in the file.
        connection.execute("PRAGMA secure_delete = ON")
        return connection

    async def add(self, session_id: str, pages: list[str]) -> StoredDocument:
        """Embed the pages and store them, or store nothing if a step fails."""
        chunks = [
            (page_number, text)
            for page_number, page in enumerate(pages, start=1)
            for text in split_page(page)
        ]
        if len(chunks) > MAX_CHUNKS:
            raise TooMuchTextError(
                f"The PDF has too much text ({len(chunks)} parts). The limit is {MAX_CHUNKS}."
            )
        vectors: list[list[float]] = []
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            texts = [f"title: none | text: {text}" for _, text in batch]
            vectors.extend(await self._embeddings.aembed_documents(texts))
        document_id = uuid.uuid4().hex
        rows = [
            (document_id, position, page_number, text, array("f", vector).tobytes())
            for position, ((page_number, text), vector) in enumerate(
                zip(chunks, vectors, strict=True)
            )
        ]
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    "INSERT INTO documents (id, session_id, pages) VALUES (?, ?, ?)",
                    (document_id, session_id, len(pages)),
                )
                connection.executemany(
                    "INSERT INTO chunks (document_id, position, page, text, vector)"
                    " VALUES (?, ?, ?, ?, ?)",
                    rows,
                )
        return StoredDocument(document_id=document_id, pages=len(pages), chunks=len(chunks))

    async def search(self, session_id: str, document_id: str, question: str) -> list[Excerpt]:
        """Return the excerpts that fit the question best, best first."""
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT chunks.position, chunks.page, chunks.text, chunks.vector
                FROM chunks
                JOIN documents ON documents.id = chunks.document_id
                WHERE chunks.document_id = ? AND documents.session_id = ?
                ORDER BY chunks.position
                """,
                (document_id, session_id),
            ).fetchall()
        if not rows:
            return []
        query_vector = await self._embeddings.aembed_query(
            f"task: search result | query: {question}"
        )
        scored = []
        for position, page, text, blob in rows:
            vector = array("f")
            vector.frombytes(blob)
            # Ollama returns unit-length vectors, so the dot product is the cosine similarity.
            score = math.sumprod(query_vector, vector)
            scored.append((score, -position, page, text))
        best = heapq.nlargest(TOP_K, scored)
        return [{"page": page, "text": text} for _, _, page, text in best]

    def has(self, session_id: str, document_id: str) -> bool:
        """Tell whether the session owns the document."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT 1 FROM documents WHERE id = ? AND session_id = ?",
                (document_id, session_id),
            ).fetchone()
        return row is not None

    def delete(self, session_id: str, document_id: str) -> bool:
        """Delete the document with its text, and tell whether it existed."""
        with closing(self._connect()) as connection:
            with connection:
                deleted = connection.execute(
                    "DELETE FROM documents WHERE id = ? AND session_id = ?",
                    (document_id, session_id),
                ).rowcount
        return deleted > 0
