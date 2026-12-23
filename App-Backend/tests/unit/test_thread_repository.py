from pathlib import Path

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.sqlite import SqliteSaver

from claim_assistant.config.database import get_checkpointer
from claim_assistant.repositories.thread_repository import (
    append_thread_message,
    create_thread,
    delete_thread,
    get_thread,
    get_thread_messages,
    list_threads,
    update_thread_meta,
)


def test_thread_repository_crud_and_edges(tmp_path: Path) -> None:
    db_file = tmp_path / "claim_assistant_test.db"

    assert list_threads(db_path=db_file) == []
    assert get_thread("missing-id", db_path=db_file) is None
    assert update_thread_meta("missing-id", title="Nope", db_path=db_file) is None
    assert append_thread_message("missing-id", "user", "hi", db_path=db_file) is None
    assert delete_thread("missing-id", db_path=db_file) is False

    chat_thread = create_thread(mode="chat", role="claims_officer", db_path=db_file)
    thread_id = chat_thread.thread_id
    assert thread_id.startswith("chat-")
    assert chat_thread.title == "New Policy Chat"

    assess_thread = create_thread(
        mode="assessment",
        role="claims_officer",
        title="Claim CLM-1001",
        claim_id="CLM-1001",
        db_path=db_file,
    )
    assert assess_thread.thread_id.startswith("assess-")
    assert len(list_threads(limit=10, db_path=db_file)) == 2

    updated = update_thread_meta(thread_id, title="Deductible Question", db_path=db_file)
    assert updated is not None
    assert updated.title == "Deductible Question"

    msg = append_thread_message(
        thread_id,
        sender="user",
        content="What is the deductible?",
        payload={"top_k": 5},
        db_path=db_file,
    )
    assert msg is not None
    assert msg.payload == {"top_k": 5}

    messages = get_thread_messages(thread_id, db_path=db_file)
    assert len(messages) == 1
    assert messages[0].content == "What is the deductible?"

    saver = get_checkpointer(db_file)
    config: RunnableConfig = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
    saved_config = saver.put(config, empty_checkpoint(), {}, {})
    assert saver.get_tuple(saved_config) is not None

    assert delete_thread(thread_id, db_path=db_file) is True
    assert get_thread(thread_id, db_path=db_file) is None
    assert get_thread_messages(thread_id, db_path=db_file) == []
    assert saver.get_tuple(saved_config) is None


def test_get_checkpointer_returns_sqlite_saver(tmp_path: Path) -> None:
    db_file = tmp_path / "checkpoints.db"
    saver = get_checkpointer(db_file)
    assert isinstance(saver, SqliteSaver)
    assert get_checkpointer(db_file) is saver
