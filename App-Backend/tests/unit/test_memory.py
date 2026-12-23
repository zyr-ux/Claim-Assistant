from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver

from claim_assistant.agents.chat_agent import chat_graph
from claim_assistant.models import ReviewRequest
from claim_assistant.rag.citations import Citation
from claim_assistant.repositories.audit_repository import append_audit_event, get_audit_timeline
from claim_assistant.repositories.review_repository import create_review_request


def test_session_memory_isolation(monkeypatch: Any) -> None:
    seen_histories: list[str] = []

    def fake_retrieve(**kwargs: Any) -> list[dict[str, Any]]:
        return []

    def fake_generate(
        question: str,
        chunks: list[dict[str, Any]],
        history_text: str = "",
        llm_client: Any = None,
    ) -> tuple[str, list[Citation]]:
        seen_histories.append(history_text)
        return f"Reply to: {question}", []

    monkeypatch.setattr(chat_graph, "hybrid_retrieve", fake_retrieve)
    monkeypatch.setattr(chat_graph, "generate_grounded_answer", fake_generate)

    graph = chat_graph.build_chat_graph(checkpointer=MemorySaver())

    graph.invoke(
        {"question": "Hello", "session_id": "sess-1"},
        config={"configurable": {"thread_id": "sess-1"}},
    )
    graph.invoke(
        {"question": "Other", "session_id": "sess-2"},
        config={"configurable": {"thread_id": "sess-2"}},
    )
    graph.invoke(
        {"question": "Follow-up", "session_id": "sess-1"},
        config={"configurable": {"thread_id": "sess-1"}},
    )

    assert seen_histories[0] == ""
    assert seen_histories[1] == ""
    assert "Hello" in seen_histories[2]
    assert "Other" not in seen_histories[2]


def test_review_idempotency_and_audit(tmp_path: Path) -> None:
    db = tmp_path / "test_kh.db"
    rev1 = create_review_request("CLM-1001", "t-1", "ready_for_human_review", "ok", "key-1", db_path=db)
    rev2 = create_review_request("CLM-1001", "t-1", "ready_for_human_review", "ok", "key-1", db_path=db)
    assert isinstance(rev1, ReviewRequest)
    assert isinstance(rev2, ReviewRequest)
    assert rev1.review_id == rev2.review_id

    append_audit_event("CLM-1001", "review_requested", "system", {"review_id": rev1.review_id}, db_path=db)
    timeline = get_audit_timeline("CLM-1001", db_path=db)
    assert len(timeline) == 1
    assert timeline[0].event_type == "review_requested"
