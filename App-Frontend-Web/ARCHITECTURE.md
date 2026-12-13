# KnowledgeHub — Frontend Web System Architecture

> **Roadmap Alignment:** Aligned with [INCREMENTAL_ROADMAP.md](../INCREMENTAL_ROADMAP.md) (Phase 3 Streamlit Frontend UI).

## 1. System Overview

`knowledge_hub_web` is the **Streamlit Web UI** for **KnowledgeHub** (Northstar Assurance). It provides a role-aware decision-support interface for **Claims Officers** and **Claims Reviewers**, communicating exclusively with the FastAPI backend over HTTP/NDJSON via [`api_client.py`](./src/knowledge_hub_web/api_client.py) while persisting local UI threads and message histories in SQLite.

---

## 2. Package & Module Layout ([App-Frontend-Web/src/knowledge_hub_web/](./src/knowledge_hub_web/))

| Module | Responsibility | Key Files |
|---|---|---|
| Root App & Config | Streamlit entrypoint, session initialization, role switcher, health/ingest bar, root `.env` & API URL config | [`app.py`](./src/knowledge_hub_web/app.py), [`config.py`](./src/knowledge_hub_web/config.py) |
| HTTP Client | Typed `httpx` wrapper for all FastAPI endpoints, role/session headers, error normalisation, and NDJSON streaming | [`api_client.py`](./src/knowledge_hub_web/api_client.py) |
| Local Thread Store | SQLite persistence for UI chat/assessment threads, metadata, and message payloads | [`thread_store.py`](./src/knowledge_hub_web/thread_store.py) |
| [`views/`](./src/knowledge_hub_web/views/) | Modular Streamlit workspace views for Q&A, claim assessment, and human review/audit | [`chat_view.py`](./src/knowledge_hub_web/views/chat_view.py), [`assessment_view.py`](./src/knowledge_hub_web/views/assessment_view.py), [`review_audit_view.py`](./src/knowledge_hub_web/views/review_audit_view.py) |

---

## 3. Data & Storage Architecture

### Runtime Storage (`App-Frontend-Web/storage/`)
- **SQLite (`App-Frontend-Web/storage/ui_threads.db`, gitignored)**: Auto-created on first run by [`thread_store.py`](./src/knowledge_hub_web/thread_store.py) with two tables:
  - `threads`: Tracks `thread_id`, `mode` (`chat` or `assessment`), `title`, `role`, `claim_id`, and timestamps.
  - `thread_messages`: Stores ordered messages (`sender`, `content`, `payload_json`) per `thread_id`.
- **Configuration ([`config.py`](./src/knowledge_hub_web/config.py))**: Loads root `.env`, sets `API_BASE_URL` from `KNOWLEDGEHUB_API_URL` (defaulting to `http://127.0.0.1:8123` locally, overridden to `http://backend:8123` in Docker Compose), and defines `ROLE_LABELS`, `ROLE_ACCESS_LEVELS`, and `SOURCE_TYPES`.

---

## 4. UI Workspaces & Views ([`views/`](./src/knowledge_hub_web/views/))

1. **Shell & Navigation ([`app.py`](./src/knowledge_hub_web/app.py))**:
   - **Top Bar**: Displays the KnowledgeHub brand, active role selector (`claims_officer` vs `claims_reviewer`), and backend health indicator + one-click **Ingest Documents** trigger.
   - **Sidebar**: Manages thread creation, switching, and deletion across `chat`, `assessment`, and `review_audit` modes.
2. **Knowledge Base Chat ([`chat_view.py`](./src/knowledge_hub_web/views/chat_view.py))**:
   - Multi-turn policy/SOP/historical-claim Q&A scoped by `active_role` and `thread_id`.
   - Supports source-type filtering and renders expandable citation cards (`_render_citations`).
3. **Claim Assessment ([`assessment_view.py`](./src/knowledge_hub_web/views/assessment_view.py))**:
   - Looks up seeded claims, streams live LangGraph assessment progress events (`_merge_stream_state`), renders coverage/estimate/evidence cards (`_render_assessment_cards`), and submits cases for human review.
4. **Reviewer Queue & Audit ([`review_audit_view.py`](./src/knowledge_hub_web/views/review_audit_view.py))**:
   - Lists pending/completed reviews (`_render_reviewer_queue`) and submits `approve`, `override` (with reason), or `request_more_information` decisions.
   - Displays the case audit timeline (`_render_audit_timeline`) and evaluation scorecard summary (`_render_eval_scorecard`).

---

## 5. Backend Integration & Streaming ([`api_client.py`](./src/knowledge_hub_web/api_client.py))

```mermaid
flowchart LR
    UI["Streamlit Views (app.py + views/)"] --> Store["SQLite ui_threads.db (thread_store.py)"]
    UI --> Client["httpx Client (api_client.py)"]
    Client -->|"X-User-Role / X-Session-Id"| API["FastAPI Backend (:8123)"]
    API -->|"JSON / NDJSON Stream"| Client
```

- **Request Context**: `_build_headers` attaches `X-User-Role` and optional `X-Session-Id` on every backend call.
- **Error Handling**: `_parse_response` normalises HTTP errors, backend `{error_code, message}` payloads, and connection failures into uniform result dictionaries so the UI never crashes on backend downtime.
- **Streaming**: `stream_preliminary_assessment` consumes `application/x-ndjson` lines from `POST /claims/{claim_id}/preliminary-assessment` and yields real-time stage updates to [`assessment_view.py`](./src/knowledge_hub_web/views/assessment_view.py).

---

## 6. Observability & Testing

### Observability & Diagnostics

The frontend surfaces backend readiness directly in the top bar via `check_health` (`GET /health`) and tracks `last_correlation_id` in Streamlit session state for tracing requests back to backend logs. All backend/network failures are caught in [`api_client.py`](./src/knowledge_hub_web/api_client.py) and rendered as structured UI alerts rather than unhandled tracebacks.

### Testing ([`tests/`](./tests/))

Tests under [`tests/`](./tests/) run offline without a live backend or Streamlit server:

1. **API Client ([`test_api_client.py`](./tests/test_api_client.py))** — Uses `httpx.MockTransport` to verify knowledge queries, error payload parsing, NDJSON assessment streaming, review decisions, and unreachable-backend handling.
2. **Thread Store ([`test_thread_store.py`](./tests/test_thread_store.py))** — Uses temporary SQLite databases to verify thread creation, metadata updates, message persistence, deletion, and missing-thread edge cases.

---

## 7. Conclusion

`knowledge_hub_web` keeps UI state, local thread persistence, and backend HTTP communication cleanly separated. Because all backend calls flow through [`api_client.py`](./src/knowledge_hub_web/api_client.py) over standard HTTP/NDJSON, the frontend works identically whether run locally against `127.0.0.1:8123` or in Docker Compose behind Caddy on a separate subdomain.
