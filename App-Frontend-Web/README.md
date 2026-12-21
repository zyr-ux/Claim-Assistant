# Claim Assistant Web UI

Streamlit frontend for **Claim Assistant** (Northstar Assurance). For component layout and state/API details, see [ARCHITECTURE.md](./ARCHITECTURE.md).

## Overview

Claim Assistant's web frontend is a **Streamlit** decision-support UI that communicates with the **FastAPI backend** over HTTP and NDJSON streaming:

- **Role-Aware Workspaces**: Supports switching between **Claims Officer** and **Claims Reviewer** roles across three views — **Chat** (policy/SOP Q&A), **Assessment** (claim evaluation & HITL submission), and **Review and Audit** (reviewer queue, audit timelines, and evaluation scorecard).
- **Async Chat, Live Streaming & Citations**: Runs chat queries in a background thread pool without blocking the UI, streams real-time LangGraph assessment progress over NDJSON, and renders interactive inline citation tooltips linked to source cards.
- **Backend-Synced Thread Persistence**: Chat and assessment threads, metadata, and message histories are persisted in the backend SQLite database via the `/threads` API (no separate frontend database).

## Prerequisites

- Python `3.12+` and [`uv`](https://docs.astral.sh/uv/) (managed from the [root project](../pyproject.toml))
- The FastAPI backend running on `http://127.0.0.1:8123` (override via `API_URL` in the root `.env`)

## Quick Start (from repo root)

```powershell
# 1. Install dependencies (if not already done)
uv sync

# 2. Start the Streamlit UI
uv run streamlit run App-Frontend-Web/src/claim_assistant_web/app.py --server.port 8124
```

Open `http://127.0.0.1:8124` in your browser.

Or run both services together via Docker Compose from the repo root (`docker compose up -d --build`), where both containers load the root `.env` (set `API_URL=http://backend:8123` for container-to-container routing).

## Using the UI

- **Sidebar Controls**: Switch between **Chat**, **Assessment**, and **Review and Audit**; manage saved threads; trigger **Corpus Ingestion**; toggle between **Claims Officer** and **Claims Reviewer**; and check live backend server status.
- **Chat**: Ask policy/SOP questions with source-type filters and expandable citations (non-blocking background execution).
- **Assessment** *(Claims Officer)*: Pick a seeded claim (e.g. `CLM-1004`) to stream live assessment progress, inspect coverage/estimate cards, and submit for human review.
- **Review and Audit** *(Claims Reviewer)*: Approve, override (with reason), or request more info on pending reviews, inspect case audit timelines, and view the evaluation scorecard.

## Development & Tests (from repo root)

```powershell
uv run pytest App-Frontend-Web/tests
uv run ruff check App-Frontend-Web/src App-Frontend-Web/tests
uv run ty check App-Frontend-Web/src App-Frontend-Web/tests
```

Thread history is stored in the backend SQLite database (`App-Backend/storage/claim_assistant.db`) and accessed over HTTP via `/threads`.
