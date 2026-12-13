# KnowledgeHub Backend (`App-Backend`)

FastAPI API and agentic RAG backend for **KnowledgeHub** (Northstar Assurance). For module design and internals, see [ARCHITECTURE.md](./ARCHITECTURE.md).

## Prerequisites

- Python `3.12+` and [`uv`](https://docs.astral.sh/uv/) (managed from the [root project](../pyproject.toml))
- A root [`.env`](../.env.example) file containing `GEMINI_API_KEY`

## Quick Start (from repo root)

```powershell
# 1. Install dependencies
uv sync

# 2. Index the synthetic corpus into ChromaDB (skips if already populated)
uv run python App-Backend/scripts/ingest_all.py --if-empty

# 3. Start the API server
uv run uvicorn knowledge_hub.api.main:app --host 127.0.0.1 --port 8123 --reload
```

Once running:
- Interactive API docs: `http://127.0.0.1:8123/docs`
- Health check: `http://127.0.0.1:8123/health`

Or run via Docker Compose from the repo root (`docker compose up --build`), which runs `ingest_all.py --if-empty` automatically on first boot.

## Common Tasks

- **Force re-ingestion**: `uv run python App-Backend/scripts/ingest_all.py` (or `POST /documents/ingest`)
- **Run unit tests**: `uv run pytest App-Backend/tests/unit`
- **Run integration tests** *(requires `GEMINI_API_KEY`)*: `uv run pytest App-Backend/tests/integration`
- **Lint & type-check**:
  ```powershell
  uv run ruff check App-Backend/src App-Backend/tests
  uv run ty check App-Backend/src App-Backend/tests
  ```

## Where Data Lives

- [`data/raw/`](./data/raw/) & [`data/seed_data/`](./data/seed_data/) — Synthetic policies, SOPs, historical claims, and JSON seed records.
- `data/chroma/` & `storage/knowledgehub.db` — Created automatically at runtime
