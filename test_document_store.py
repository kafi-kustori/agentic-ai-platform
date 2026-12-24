import asyncio
import math
import sqlite3
import zlib
from contextlib import closing
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings

import document_store
from document_store import (
    BATCH_SIZE,
    TOP_K,
    DocumentStore,
    StoredDocument,
    TooMuchTextError,
    get_embeddings,
)

DIMENSION = 4096
_PREFIXES = ("title: none | text: ", "task: search result | query: ")

PAGES = [
    "Photosynthesis is how green plants make food from sunlight and water.",
    "The capital of France is Paris, a city on the river Seine.",
    "Cloud computing offers on-demand access to shared computing resources.",
    "The Moon orbits the Earth and causes the ocean tides.",
    "A balanced diet includes fruit, vegetables, grains and protein.",
    "Volcanoes form where hot molten rock rises through the Earth's crust.",
]


class FakeEmbeddings(Embeddings):
    """Hash each word into a fixed-size vector and remember the texts it received."""

    def __init__(self, fail_after: int | None = None) -> None:
        self.texts: list[str] = []
        self.batches: list[list[str]] = []
        self.fail_after = fail_after

    def _vector(self, text: str) -> list[float]:
        for prefix in _PREFIXES:
            if text.startswith(prefix):
                text = text[len(prefix) :]
                break
        vector = [0.0] * DIMENSION
        for word in text.lower().split():
            vector[zlib.crc32(word.encode("utf-8")) % DIMENSION] += 1.0
        length = math.sqrt(sum(value * value for value in vector))
        return [value / length for value in vector] if length else vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        self.texts.extend(texts)
        if self.fail_after is not None and len(self.texts) > self.fail_after:
            raise RuntimeError("embedding failed")
        return [self._vector(text) for text in texts]

    async def aembed_query(self, text: str) -> list[float]:
        self.texts.append(text)
        return self._vector(text)


def count_rows(path: Path, table: str) -> int:
    with closing(sqlite3.connect(path)) as connection:
        return connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_search_returns_matching_chunk_first_with_page(tmp_path):
    store = DocumentStore(FakeEmbeddings(), tmp_path / "documents.db")
    stored = asyncio.run(store.add("session-1", PAGES))
    results = asyncio.run(
        store.search("session-1", stored.document_id, "Which city is the capital of France?")
    )
    assert len(results) == TOP_K
    assert results[0]["page"] == 2
    assert "Paris" in results[0]["text"]


def test_embeddings_receive_prefixed_text_but_plain_text_is_stored(tmp_path):
    embeddings = FakeEmbeddings()
    store = DocumentStore(embeddings, tmp_path / "documents.db")
    stored = asyncio.run(store.add("session-1", ["A page about the ocean and its tides."]))
    assert isinstance(stored, StoredDocument)
    assert (stored.pages, stored.chunks) == (1, 1)
    assert embeddings.texts == ["title: none | text: A page about the ocean and its tides."]
    results = asyncio.run(store.search("session-1", stored.document_id, "ocean tides"))
    assert results[0]["text"] == "A page about the ocean and its tides."
    assert results[0]["page"] == 1
    assert embeddings.texts[-1] == "task: search result | query: ocean tides"


def test_other_session_cannot_use_document(tmp_path):
    embeddings = FakeEmbeddings()
    store = DocumentStore(embeddings, tmp_path / "documents.db")
    stored = asyncio.run(store.add("session-1", ["Some text about planets and stars."]))
    assert store.has("session-1", stored.document_id)
    assert not store.has("session-2", stored.document_id)
    calls_before = len(embeddings.texts)
    assert asyncio.run(store.search("session-2", stored.document_id, "planets")) == []
    assert len(embeddings.texts) == calls_before
    assert store.delete("session-2", stored.document_id) is False
    assert store.has("session-1", stored.document_id)
    assert len(asyncio.run(store.search("session-1", stored.document_id, "planets"))) == 1


def test_documents_in_same_session_are_searched_separately(tmp_path):
    store = DocumentStore(FakeEmbeddings(), tmp_path / "documents.db")
    first = asyncio.run(store.add("session-1", ["The ocean tide is pulled by the Moon."]))
    second = asyncio.run(store.add("session-1", ["The Moon is a natural satellite of Earth."]))
    assert first.document_id != second.document_id
    first_results = asyncio.run(
        store.search("session-1", first.document_id, "Moon satellite Earth")
    )
    assert [item["text"] for item in first_results] == ["The ocean tide is pulled by the Moon."]
    second_results = asyncio.run(
        store.search("session-1", second.document_id, "ocean tide")
    )
    assert [item["text"] for item in second_results] == [
        "The Moon is a natural satellite of Earth."
    ]


def test_delete_removes_document_and_chunks(tmp_path):
    path = tmp_path / "documents.db"
    embeddings = FakeEmbeddings()
    store = DocumentStore(embeddings, path)
    stored = asyncio.run(
        store.add("session-1", ["Text about rivers and mountains.", "More text about valleys."])
    )
    assert stored.pages == 2
    assert stored.chunks == 2
    assert count_rows(path, "chunks") == 2
    assert store.delete("session-1", stored.document_id) is True
    assert not store.has("session-1", stored.document_id)
    calls_before = len(embeddings.texts)
    assert asyncio.run(store.search("session-1", stored.document_id, "rivers")) == []
    assert len(embeddings.texts) == calls_before
    assert count_rows(path, "chunks") == 0
    assert count_rows(path, "documents") == 0
    assert store.delete("session-1", stored.document_id) is False


def test_embeddings_are_requested_in_batches(tmp_path):
    embeddings = FakeEmbeddings()
    store = DocumentStore(embeddings, tmp_path / "documents.db")
    pages = [f"Page {number} describes a different topic with enough text." for number in range(40)]
    stored = asyncio.run(store.add("session-1", pages))
    assert stored.chunks == 40
    assert len(embeddings.batches) > 1
    assert all(len(batch) <= BATCH_SIZE for batch in embeddings.batches)
    assert sum(len(batch) for batch in embeddings.batches) == 40


def test_too_much_text_is_rejected_before_embedding(tmp_path, monkeypatch):
    monkeypatch.setattr(document_store, "MAX_CHUNKS", 2)
    embeddings = FakeEmbeddings()
    path = tmp_path / "documents.db"
    store = DocumentStore(embeddings, path)
    pages = [
        "First page with plenty of text.",
        "Second page with plenty of text.",
        "Third page with plenty of text.",
    ]
    with pytest.raises(TooMuchTextError) as error:
        asyncio.run(store.add("session-1", pages))
    assert "3 parts" in str(error.value)
    assert "limit is 2" in str(error.value)
    assert embeddings.texts == []
    assert count_rows(path, "documents") == 0
    assert count_rows(path, "chunks") == 0


def test_failed_embedding_stores_nothing(tmp_path):
    embeddings = FakeEmbeddings(fail_after=BATCH_SIZE)
    path = tmp_path / "documents.db"
    store = DocumentStore(embeddings, path)
    pages = [f"Page number {number} contains enough words to be kept." for number in range(20)]
    with pytest.raises(RuntimeError, match="embedding failed"):
        asyncio.run(store.add("session-1", pages))
    assert len(embeddings.batches) == 2
    assert count_rows(path, "documents") == 0
    assert count_rows(path, "chunks") == 0


def test_documents_persist_when_store_is_reopened(tmp_path):
    path = tmp_path / "documents.db"
    embeddings = FakeEmbeddings()
    store = DocumentStore(embeddings, path)
    stored = asyncio.run(store.add("session-1", ["Persistent text about databases and tables."]))
    reopened = DocumentStore(embeddings, path)
    assert reopened.has("session-1", stored.document_id)
    results = asyncio.run(
        reopened.search("session-1", stored.document_id, "databases and tables")
    )
    assert results[0]["text"] == "Persistent text about databases and tables."


def test_get_embeddings_uses_cpu_only():
    embeddings = get_embeddings()
    assert embeddings.model == "embeddinggemma:300m-qat-q8_0"
    assert embeddings.num_gpu == 0
