from pathlib import Path

from claim_assistant_web.thread_store import (
    append_thread_message,
    create_thread,
    delete_thread,
    get_thread,
    get_thread_messages,
    list_threads,
    update_thread_meta,
)


def test_thread_lifecycle_and_messages(tmp_path: Path) -> None:
    db = tmp_path / "threads.db"

    chat_thread = create_thread(mode="chat", role="claims_officer", db_path=db)
    assert chat_thread["thread_id"].startswith("chat-")
    assert chat_thread["title"] == "New Policy Chat"

    assess_thread = create_thread(
        mode="assessment",
        role="claims_officer",
        title="CLM-1004 — Assessment",
        claim_id="CLM-1004",
        db_path=db,
    )
    assert assess_thread["thread_id"].startswith("assess-")
    assert assess_thread["claim_id"] == "CLM-1004"

    append_thread_message(
        thread_id=chat_thread["thread_id"],
        sender="user",
        content="Is windscreen covered?",
        db_path=db,
    )
    append_thread_message(
        thread_id=chat_thread["thread_id"],
        sender="assistant",
        content="Yes under POL-001.",
        payload={"citations": [{"document_id": "POL-001"}]},
        db_path=db,
    )
    update_thread_meta(thread_id=chat_thread["thread_id"], title="Is windscreen covered?", db_path=db)

    messages = get_thread_messages(chat_thread["thread_id"], db_path=db)
    assert len(messages) == 2
    assert messages[1]["payload"]["citations"][0]["document_id"] == "POL-001"

    threads = list_threads(db_path=db)
    assert len(threads) == 2
    assert threads[0]["thread_id"] == chat_thread["thread_id"]

    delete_thread(chat_thread["thread_id"], db_path=db)
    assert get_thread(chat_thread["thread_id"], db_path=db) is None
    assert get_thread_messages(chat_thread["thread_id"], db_path=db) == []


def test_missing_thread_returns_none(tmp_path: Path) -> None:
    db = tmp_path / "empty.db"
    assert get_thread("chat-missing", db_path=db) is None
    assert list_threads(db_path=db) == []
