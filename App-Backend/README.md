# Claim Assistant Backend

FastAPI API and agentic RAG backend for **Claim Assistant** (Northstar Assurance). For detailed module design, Mermaid diagrams, and API/storage internals, see [ARCHITECTURE.md](./ARCHITECTURE.md).

## Overview

Claim Assistant's backend is a FastAPI-powered decision-support service for motor insurance claims that combines grounded hybrid RAG, deterministic business tools, and a non-deterministic LangGraph multi-agent workflow:

- **FastAPI Service Layer**: Exposes REST and NDJSON streaming endpoints for document ingestion, knowledge Q&A, claim assessments, human reviews, and case audit timelines, with request tracing and role-based header validation.
- **Orchestration & Sub-Agents**: An orchestrator validates incoming prompts with input guardrails and routes requests (via explicit claim IDs or structured LLM routing) to either a **Chat sub-agent** (for greetings, general help, and policy/SOP Q&A) or an **Assessment sub-agent** (for end-to-end claim evaluation).
- **Grounded Hybrid RAG & Tools**: Both sub-agents run in a bounded ReAct tool loop (`tool_search_knowledge` backed by ChromaDB + BM25 + RRF fusion with role-based access filtering, plus deterministic claim, policy coverage, and repair-estimate tools) and filter/renumber citations so only referenced sources are returned.
- **Human-in-the-Loop & Persistence**: Claim assessments pause at a LangGraph `interrupt` checkpoint for human review. Threads, messages, reviews, and audit events use the SQLAlchemy ORM with SQLite (`storage/claim_assistant.db`), which also stores LangGraph checkpoints.

## Prerequisites

- Python `3.12+` and [`uv`](https://docs.astral.sh/uv/) (managed from the [root project](../pyproject.toml))
- A root [`.env`](../.env.example) file containing `GEMINI_API_KEY`

## Quick Start (from repo root)

The app creates its schema on first database access. If you used the previous schema, stop the app and remove the old SQLite database before starting it again.

```powershell
# 1. Install dependencies
uv sync

# 2. Index the synthetic corpus into ChromaDB (skips if already populated)
uv run python App-Backend/scripts/ingest_all.py --if-empty

# 3. Start the API server
uv run uvicorn claim_assistant.api.main:app --host 127.0.0.1 --port 8123 --reload
```

Once running:
- Interactive API docs: `http://127.0.0.1:8123/docs`
- Health check: `http://127.0.0.1:8123/health`

Or run via Docker Compose from the repo root (`docker compose up --build`), which runs `ingest_all.py --if-empty` automatically on first boot.

## Common Tasks

- **Force re-ingestion**: `uv run python App-Backend/scripts/ingest_all.py` (or `POST /documents/ingest`)
- **Reset local databases**:
  ```powershell
  # Reset SQLite only (keeps ChromaDB embeddings)
  uv run python App-Backend/scripts/reset_all.py

  # Reset both SQLite and ChromaDB
  uv run python App-Backend/scripts/reset_all.py --all

  # Linux (if using Docker)
  sudo "$(which uv)" run App-Backend/scripts/reset_all.py
  ```
- **Run unit tests**: `uv run pytest App-Backend/tests/unit`
- **Run integration tests**: `uv run pytest App-Backend/tests/integration`
- **Run evaluation benchmarks**: `uv run pytest App-Backend/tests/evaluation`
- **Run the full backend suite**: `uv run pytest App-Backend/tests` (no Gemini credentials needed)
- **Lint & type-check**:
  ```powershell
  uv run ruff check App-Backend/src App-Backend/tests
  uv run ty check App-Backend/src App-Backend/tests
  ```

## Where Data Lives

- [`data/raw/`](./data/raw/) & [`data/seed_data/`](./data/seed_data/) — Synthetic policies, SOPs, historical claims, and JSON seed records.
- `data/chroma/` & `storage/claim_assistant.db` — Created automatically at runtime
