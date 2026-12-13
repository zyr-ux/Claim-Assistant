# KnowledgeHub Web UI (`App-Frontend-Web`)

Streamlit showcase UI for **KnowledgeHub** (Northstar Assurance Motor Claims Assistant), consuming the FastAPI backend in `App-Backend/`.

## Features
- **Top Role Switcher & Health Bar:** Switch between `Claims Officer` and `Claims Reviewer`, inspect live `SQLite`/`ChromaDB` readiness, and view `X-Correlation-Id` trace IDs.
- **SQLite Thread Sidebar:** Persistent `Previous Threads` list (`storage/ui_threads.db`) with **Chat** and **Assessment** creation buttons plus **Reviewer Queue & Audit** navigation.
- **Knowledge Base Q&A Chat:** Multi-turn grounded chat with `source_types` filtering, `top_k` control, applied access-level visibility, abstention highlights, and expandable citations.
- **Claim Assessment (`CLM-1004` Demo):** Claim selector, live NDJSON streaming progress, Policy/Evidence/Repair Estimate breakdown cards, and idempotent review submission.
- **Reviewer Queue & Audit Timeline:** Pending review queue with `approve`, `override` (reason required), and `request_more_information` actions, plus append-only case audit timelines.

## Running Locally

1. Start the FastAPI backend from `App-Backend/`:
```powershell
uv run --directory App-Backend uvicorn knowledge_hub.api.main:app --host 127.0.0.1 --port 8000
```

2. Start the Streamlit UI from `App-Frontend-Web/`:
```powershell
uv run --directory App-Frontend-Web streamlit run src/knowledge_hub_web/app.py
```

3. Run UI unit tests:
```powershell
uv run --directory App-Frontend-Web pytest
```
