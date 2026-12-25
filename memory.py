"""SQLite storage for the conversation turns of each session."""

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import TypedDict

DATABASE_PATH = Path(__file__).resolve().parent / "data" / "conversations.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL,
    message TEXT NOT NULL,
    question TEXT NOT NULL,
    response TEXT NOT NULL,
    english TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS turns_session_id ON turns (session_id);
"""


class Turn(TypedDict):
    """One request and its answer in a session."""

    message: str
    question: str
    response: str
    english: str


class ConversationMemory:
    """Conversation turns of all sessions. Every method only sees the given session."""

    def __init__(self, path: Path = DATABASE_PATH) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection:
            with connection:
                connection.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._path)
        # Deleted text is overwritten in the file.
        connection.execute("PRAGMA secure_delete = ON")
        return connection

    def add(self, session_id: str, turn: Turn) -> None:
        """Store one turn of the session."""
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    "INSERT INTO turns"
                    " (session_id, message, question, response, english)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (
                        session_id,
                        turn["message"],
                        turn["question"],
                        turn["response"],
                        turn["english"],
                    ),
                )

    def last(self, session_id: str, limit: int) -> list[Turn]:
        """Return the newest `limit` turns of the session, oldest first."""
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT message, question, response, english FROM turns"
                " WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        rows.reverse()
        return [
            {
                "message": message,
                "question": question,
                "response": response,
                "english": english,
            }
            for message, question, response, english in rows
        ]

    def clear(self, session_id: str) -> None:
        """Delete every turn of the session."""
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    "DELETE FROM turns WHERE session_id = ?", (session_id,)
                )
