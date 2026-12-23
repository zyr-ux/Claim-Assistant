from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from claim_assistant.api.main import app


def _patch_thread_db(monkeypatch: Any, db_file: Path) -> None:
    monkeypatch.setattr("claim_assistant.config.database.SQLITE_DB_PATH", db_file)


def test_threads_api_lifecycle(tmp_path: Path, monkeypatch: Any) -> None:
    db_file = tmp_path / "threads_api.db"
    _patch_thread_db(monkeypatch, db_file)
    client = TestClient(app)
    headers = {"X-User-Role": "claims_officer"}

    created = client.post("/threads", json={"mode": "chat", "title": "Policy Q&A"}, headers=headers)
    assert created.status_code == 201
    thread_id = created.json()["thread_id"]
    assert created.json()["role"] == "claims_officer"

    listed = client.get("/threads", headers=headers)
    assert listed.status_code == 200
    assert len(listed.json()["threads"]) == 1

    fetched = client.get(f"/threads/{thread_id}", headers=headers)
    assert fetched.status_code == 200
    assert fetched.json()["title"] == "Policy Q&A"

    patched = client.patch(f"/threads/{thread_id}", json={"title": "Updated Title"}, headers=headers)
    assert patched.status_code == 200
    assert patched.json()["title"] == "Updated Title"

    appended = client.post(
        f"/threads/{thread_id}/messages",
        json={"sender": "user", "content": "Hello", "payload": {"citations": []}},
        headers=headers,
    )
    assert appended.status_code == 201
    assert appended.json()["content"] == "Hello"
    assert isinstance(appended.json()["id"], int)
    assert appended.json()["payload"] == {"citations": []}

    messages = client.get(f"/threads/{thread_id}/messages", headers=headers)
    assert messages.status_code == 200
    assert messages.json()["messages"] == [appended.json()]

    deleted = client.delete(f"/threads/{thread_id}", headers=headers)
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True

    missing = client.get(f"/threads/{thread_id}", headers=headers)
    assert missing.status_code == 404
    assert missing.json()["error_code"] == "THREAD_NOT_FOUND"


def test_threads_api_errors_and_validation(tmp_path: Path, monkeypatch: Any) -> None:
    db_file = tmp_path / "threads_api_edges.db"
    _patch_thread_db(monkeypatch, db_file)
    client = TestClient(app)

    bad_role = client.get("/threads", headers={"X-User-Role": "guest"})
    assert bad_role.status_code == 403

    bad_mode = client.post("/threads", json={"mode": "unknown"}, headers={"X-User-Role": "claims_officer"})
    assert bad_mode.status_code == 422

    missing_msg = client.post(
        "/threads/chat-doesnotexist/messages",
        json={"sender": "user", "content": "hi"},
        headers={"X-User-Role": "claims_officer"},
    )
    assert missing_msg.status_code == 404
