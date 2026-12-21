# Claim Assistant — Frontend Web System Architecture

## 1. System Overview

`claim_assistant_web` is the **Streamlit Web UI** for **Claim Assistant** (Northstar Assurance). It provides a role-aware decision-support interface for **Claims Officers** and **Claims Reviewers**, communicating exclusively with the FastAPI backend over HTTP/NDJSON via [`api_client.py`](./src/claim_assistant_web/api_client.py) while persisting local UI threads and message histories in SQLite.

```mermaid
flowchart TD
    User["User (Claims Officer / Reviewer)"] --> App["Streamlit App Shell (Sidebar & Role Switcher)"]

    App --> Chat["Chat View (Async)"]
    App --> Assess["Assessment View (NDJSON Stream)"]
    App --> Review["Review & Audit View"]

    Chat --> Cite["Inline Citation Tooltips & Cards"]
    Assess --> Cite

    Chat --> Store["Local Thread Store"]
    Assess --> Store

    Chat --> API["HTTP Client & Cache -> FastAPI Backend"]
    Assess --> API
    Review --> API
```

---

## 2. Package & Module Layout ([App-Frontend-Web/src/claim_assistant_web/](./src/claim_assistant_web/))

| Module | Responsibility | Key Files |
|---|---|---|
| Root App & Config | Streamlit entrypoint, session initialization, sidebar navigation, role switcher, health/ingest controls, root `.env` & API URL config | [`app.py`](./src/claim_assistant_web/app.py), [`config.py`](./src/claim_assistant_web/config.py) |
| HTTP Client | Typed `httpx` wrapper for all FastAPI endpoints, role/session headers, error normalisation, and NDJSON streaming | [`api_client.py`](./src/claim_assistant_web/api_client.py) |
| Caching & Executors | Streamlit `@st.cache_data` API wrappers, cache invalidation, and shared `ThreadPoolExecutor` for async chat | [`cache.py`](./src/claim_assistant_web/cache.py) |
| UI Helpers | Label/timestamp formatting, status badge styling, correlation ID tracking, and error/role-warning banners | [`helpers.py`](./src/claim_assistant_web/helpers.py) |
| Local Thread Store | SQLite persistence for UI chat/assessment threads, metadata, and message payloads | [`thread_store.py`](./src/claim_assistant_web/thread_store.py) |
| [`components/`](./src/claim_assistant_web/components/) | Reusable Streamlit UI components for sidebar navigation/threads and interactive inline citation tooltips | [`sidebar.py`](./src/claim_assistant_web/components/sidebar.py), [`citations.py`](./src/claim_assistant_web/components/citations.py) |
| [`views/`](./src/claim_assistant_web/views/) | Modular Streamlit workspace views for Q&A, claim assessment, and human review/audit | [`chat_view.py`](./src/claim_assistant_web/views/chat_view.py), [`assessment_view.py`](./src/claim_assistant_web/views/assessment_view.py), [`review_audit_view.py`](./src/claim_assistant_web/views/review_audit_view.py) |

---

## 3. Data & Storage Architecture

### Runtime Storage (`App-Frontend-Web/storage/`)
- **SQLite (`App-Frontend-Web/storage/threads_history.db`, gitignored)**: Auto-created on first run by [`thread_store.py`](./src/claim_assistant_web/thread_store.py) with two tables:
  - `threads`: Tracks `thread_id`, `mode` (`chat` or `assessment`), `title`, `role`, `claim_id`, and timestamps.
  - `thread_messages`: Stores ordered messages (`sender`, `content`, `payload_json`) per `thread_id`.
- **Configuration ([`config.py`](./src/claim_assistant_web/config.py))**: Loads root `.env`, sets `API_BASE_URL` from `API_URL` (defaulting to `http://127.0.0.1:8123`) and `TOP_K` (default `5`), and defines `ROLE_LABELS`, `ROLE_ACCESS_LEVELS`, and `SOURCE_TYPES`.

---

## 4. UI Workspaces & Views ([`views/`](./src/claim_assistant_web/views/))

1. **Shell & Navigation ([`app.py`](./src/claim_assistant_web/app.py), [`components/sidebar.py`](./src/claim_assistant_web/components/sidebar.py))**:
   - **Sidebar**: Hosts view navigation (**Chat**, **Assessment**, **Review and Audit**), thread creation/switching/deletion, the **Corpus Ingestion** expander (`POST /documents/ingest`), the **Active Role** segmented control (`claims_officer` vs `claims_reviewer`), and the live backend status indicator (`cached_check_health`).
2. **Knowledge Base Chat ([`chat_view.py`](./src/claim_assistant_web/views/chat_view.py))**:
   - Multi-turn policy/SOP/historical-claim Q&A scoped by `active_role` and `thread_id`.
   - Runs queries on a background `ThreadPoolExecutor` (`get_chat_executor`) with `@st.fragment(run_every="0.3s")` polling (`_poll_pending_chat`), supports source-type filtering, and renders interactive inline citation tooltips linked to source cards ([`components/citations.py`](./src/claim_assistant_web/components/citations.py)).
3. **Claim Assessment ([`assessment_view.py`](./src/claim_assistant_web/views/assessment_view.py))**:
   - Restricted to `claims_officer`; looks up seeded claims, streams live LangGraph assessment progress events (`_merge_stream_state`, `_render_workflow_progress`), renders claim record, review decision, and coverage/estimate/evidence cards with inline citation tooltips ([`components/citations.py`](./src/claim_assistant_web/components/citations.py)), and submits cases for human review with an idempotency key.
4. **Review & Audit ([`review_audit_view.py`](./src/claim_assistant_web/views/review_audit_view.py))**:
   - Restricted to `claims_reviewer`; uses a segmented control to switch between the **Reviewer Queue** (`_render_reviewer_queue` for `approve`, `override`, or `request_more_information` decisions with cache invalidation), **Audit Timeline** (`_render_audit_timeline`), and **Evaluation Scorecard** (`_render_eval_scorecard`).

---

## 5. Backend Integration & Streaming ([`api_client.py`](./src/claim_assistant_web/api_client.py))

- **Request Context**: `_build_headers` attaches `X-User-Role` and optional `X-Session-Id` on every backend call.
- **Error Handling**: `_parse_response` normalises HTTP errors, backend `{error_code, message}` payloads, and connection failures into uniform result dictionaries so the UI never crashes on backend downtime.
- **Streaming**: `stream_preliminary_assessment` consumes `application/x-ndjson` lines from `POST /claims/{claim_id}/preliminary-assessment` and yields real-time stage updates to [`assessment_view.py`](./src/claim_assistant_web/views/assessment_view.py).

---

## 6. Observability & Testing

### Observability & Diagnostics

The frontend surfaces backend readiness in the sidebar via `cached_check_health` (`GET /health`) and tracks `last_correlation_id` in Streamlit session state for tracing requests back to backend logs. All backend/network failures are caught in [`api_client.py`](./src/claim_assistant_web/api_client.py) and rendered as structured UI alerts rather than unhandled tracebacks.

### Testing ([`tests/`](./tests/))

Tests under [`tests/`](./tests/) run offline without a live backend or Streamlit server:

1. **API Client ([`test_api_client.py`](./tests/test_api_client.py))** — Uses `httpx.MockTransport` to verify knowledge queries, error payload parsing, NDJSON assessment streaming, review decisions, and unreachable-backend handling.
2. **Thread Store ([`test_thread_store.py`](./tests/test_thread_store.py))** — Uses temporary SQLite databases to verify thread creation, metadata updates, message persistence, deletion, and missing-thread edge cases.
3. **UI Views ([`test_ui_views.py`](./tests/test_ui_views.py))** — Tests UI helpers, stream state merging, effective claim status resolution, role restrictions, and view rendering logic with mocked Streamlit/API calls.

---

## 7. Conclusion

`claim_assistant_web` keeps UI state, local thread persistence, and backend HTTP communication cleanly separated. Because all backend calls flow through [`api_client.py`](./src/claim_assistant_web/api_client.py) over standard HTTP/NDJSON, the frontend works identically whether run locally against `127.0.0.1:8123` or in Docker Compose behind Caddy on a separate subdomain.
