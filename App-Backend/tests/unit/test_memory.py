from pathlib import Path

from knowledge_hub.memory.session_store import append_message, get_session_history
from knowledge_hub.repositories.audit_repository import append_audit_event, get_audit_timeline
from knowledge_hub.repositories.review_repository import create_review_request


def test_session_memory_isolation(tmp_path: Path) -> None:
    db = tmp_path / "test_kh.db"
    append_message("sess-1", "user", "Hello", db_path=db)
    append_message("sess-2", "user", "Other", db_path=db)

    hist_1 = get_session_history("sess-1", db_path=db)
    hist_2 = get_session_history("sess-2", db_path=db)
    assert len(hist_1) == 1
    assert hist_1[0]["content"] == "Hello"
    assert len(hist_2) == 1
    assert hist_2[0]["content"] == "Other"


def test_review_idempotency_and_audit(tmp_path: Path) -> None:
    db = tmp_path / "test_kh.db"
    rev1 = create_review_request("CLM-1001", "t-1", "ready_for_human_review", "ok", "key-1", db_path=db)
    rev2 = create_review_request("CLM-1001", "t-1", "ready_for_human_review", "ok", "key-1", db_path=db)
    assert rev1["review_id"] == rev2["review_id"]

    append_audit_event("CLM-1001", "review_requested", "system", {"review_id": rev1["review_id"]}, db_path=db)
    timeline = get_audit_timeline("CLM-1001", db_path=db)
    assert len(timeline) == 1
    assert timeline[0]["event_type"] == "review_requested"
