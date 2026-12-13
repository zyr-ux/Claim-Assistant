# KnowledgeHub — Motor Claims Resolution Assistant

[![Tests](https://img.shields.io/github/actions/workflow/status/zyr-ux/LTM-Incremental-Project/tests.yml?label=Tests)](https://github.com/zyr-ux/LTM-Incremental-Project/actions/workflows/tests.yml)

KnowledgeHub is an internal motor insurance claims decision-support platform for **Northstar Assurance** (synthetic data only). It combines grounded hybrid RAG over policies, SOPs, and historical claims, deterministic Python business tools, a human-in-the-loop LangGraph assessment workflow, a FastAPI backend, and a Streamlit web UI.

## Projects & Documentation

| Project | Responsibility |
| --- | --- |
| [Backend](App-Backend/) | FastAPI, ChromaDB + hybrid RAG, deterministic tools, LangGraph HITL workflows, SQLite audit/reviews |
| [Frontend](App-Frontend-Web/) | Streamlit workspaces for Claims Officers and Claims Reviewers, local SQLite thread history |

---

## Run with Docker Compose

1. **Create root `.env`** from [`.env.example`](.env.example) and set your `GEMINI_API_KEY`.
2. **Start both services** from the repository root:
   ```powershell
   docker compose up -d --build
   ```
   - On first boot, the backend automatically runs [`ingest_all.py --if-empty`](App-Backend/scripts/ingest_all.py) to populate ChromaDB before starting `uvicorn` on port `8123`.
   - The frontend waits for `backend` (`/health`) to become healthy and starts Streamlit on port `8124`.
3. **Open the app**: `http://127.0.0.1:8124` (API docs at `http://127.0.0.1:8123/docs`).

---

## Run Locally

Both folders share a single root `uv` project (`knowledge_hub`). Run all commands from the repository root:

1. **Install dependencies**:
   ```powershell
   uv sync
   ```
2. **Ingest documents into ChromaDB (first time only)**:
   ```powershell
   uv run python App-Backend/scripts/ingest_all.py --if-empty
   ```
3. **Start the Backend API** (Terminal 1):
   ```powershell
   uv run uvicorn knowledge_hub.api.main:app --host 127.0.0.1 --port 8123 --reload
   ```
4. **Start the Frontend UI** (Terminal 2):
   ```powershell
   uv run streamlit run App-Frontend-Web/src/knowledge_hub_web/app.py --server.port 8124
   ```
5. **Run tests, lint & type checks**:
   ```powershell
   uv run pytest App-Backend/tests/unit App-Frontend-Web/tests
   uv run ruff check App-Backend/src App-Backend/tests App-Frontend-Web/src App-Frontend-Web/tests
   uv run ty check
   ```

---

## Walk Through a Demo Claim

1. Open `http://127.0.0.1:8124` and use the top-bar role switcher (**Claims Officer** / **Claims Reviewer**).
2. In **Chat**, ask policy or SOP questions with source-type filtering and expandable citations.
3. In **Claim Assessment**, select a seeded claim (e.g. **`CLM-1004`**) to stream live LangGraph progress, inspect coverage/estimate cards, and submit for human review.
4. Switch to **Claims Reviewer** and open **Reviewer Queue & Audit** to `approve`, `override` (with reason), or `request_more_information`, then inspect the append-only audit timeline.

---

## Serve over HTTPS with Caddy

Run Caddy on the **same host** as Docker Compose. Replace `example.com` with your domain, keeping the `claims` and `claims-api` subdomains and default ports (frontend `8124`, backend `8123`).

### 1. Caddyfile

```caddyfile
claims.example.com {
    reverse_proxy 127.0.0.1:8124
}

claims-api.example.com {
    reverse_proxy 127.0.0.1:8123
}
```

### 2. Deployment Notes

1. **DNS & firewall**: Point `claims.example.com` and `claims-api.example.com` at the Caddy host with ports `80` and `443` open.
2. **Internal routing**: Inside [`compose.yaml`](compose.yaml), `frontend` talks to `backend` server-side via `KNOWLEDGEHUB_API_URL=http://backend:8123`, so no browser CORS config is required for Streamlit.
3. **Validate & verify**: Run `caddy validate --config Caddyfile --adapter caddyfile`, reload Caddy, and check readiness at `https://claims-api.example.com/health`.
