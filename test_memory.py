from pathlib import Path

import memory
from memory import ConversationMemory


def make_turn(number: int) -> memory.Turn:
    """Build a numbered turn."""
    return {
        "message": f"message {number}",
        "question": f"question {number}",
        "response": f"response {number}",
        "english": f"english {number}",
    }


def test_last_returns_newest_turns_oldest_first(tmp_path):
    path = tmp_path / "conversations.db"
    conversations = ConversationMemory(path)
    for number in range(1, 5):
        conversations.add("session-1", make_turn(number))
    assert conversations.last("session-1", 2) == [make_turn(3), make_turn(4)]
    assert conversations.last("session-1", 10) == [
        make_turn(1),
        make_turn(2),
        make_turn(3),
        make_turn(4),
    ]
    assert conversations.last("session-1", 0) == []


def test_clear_only_removes_the_given_session(tmp_path):
    conversations = ConversationMemory(tmp_path / "conversations.db")
    conversations.add("session-1", make_turn(1))
    conversations.add("session-2", make_turn(2))
    conversations.clear("session-1")
    assert conversations.last("session-1", 10) == []
    assert conversations.last("session-2", 10) == [make_turn(2)]
    conversations.clear("session-1")
    assert conversations.last("session-2", 10) == [make_turn(2)]


def test_sessions_never_see_each_others_turns(tmp_path):
    conversations = ConversationMemory(tmp_path / "conversations.db")
    conversations.add("session-1", make_turn(1))
    conversations.add("session-2", make_turn(2))
    assert conversations.last("session-1", 10) == [make_turn(1)]
    assert conversations.last("session-2", 10) == [make_turn(2)]
    assert conversations.last("session-3", 10) == []


def test_turns_survive_a_new_memory_on_the_same_file(tmp_path):
    path = Path(tmp_path) / "conversations.db"
    conversations = ConversationMemory(path)
    conversations.add("session-1", make_turn(1))
    conversations.add("session-1", make_turn(2))
    reopened = ConversationMemory(path)
    assert reopened.last("session-1", 10) == [make_turn(1), make_turn(2)]
    reopened.add("session-1", make_turn(3))
    assert conversations.last("session-1", 2) == [make_turn(2), make_turn(3)]
