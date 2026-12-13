# KnowledgeHub Web UI (`App-Frontend-Web`)

Streamlit frontend for **KnowledgeHub** (Northstar Assurance). For component layout and state/API details, see [ARCHITECTURE.md](./ARCHITECTURE.md).

## Prerequisites

- Python `3.12+` and [`uv`](https://docs.astral.sh/uv/) (managed from the [root project](../pyproject.toml))
- The FastAPI backend running on `http://127.0.0.1:8123` (override via `KNOWLEDGEHUB_API_URL` in the root `.env`)

## Quick Start (from repo root)

```powershell
# 1. Install dependencies (if not already done)
uv sync

# 2. Start the Streamlit UI
uv run streamlit run App-Frontend-Web/src/knowledge_hub_web/app.py --server.port 8124
```

Open `http://127.0.0.1:8124` in your browser.

Or run both services together via Docker Compose from the repo root (`docker compose up --build`), where `frontend` connects to `http://backend:8123` automatically.

## Using the UI

- **Role Switcher (Top Bar)**: Toggle between **Claims Officer** and **Claims Reviewer** without signing in; check live backend `SQLite`/`ChromaDB` health or trigger document ingestion.
- **Chat**: Ask policy/SOP questions with source-type filters and expandable citations.
- **Claim Assessment**: Pick a seeded claim (e.g. `CLM-1004`) to stream live assessment progress and submit for human review.
- **Reviewer Queue & Audit**: Approve, override (with reason), or request more info on pending reviews, and inspect case audit timelines.

## Development & Tests (from repo root)

```powershell
uv run pytest App-Frontend-Web/tests
uv run ruff check App-Frontend-Web/src App-Frontend-Web/tests
uv run ty check App-Frontend-Web/src App-Frontend-Web/tests
```

Local UI threads are stored in `storage/ui_threads.db` (auto-created at runtime, gitignored).
