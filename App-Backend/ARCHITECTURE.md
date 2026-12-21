# Claim Assistant — Backend System Architecture

## 1. System Overview

Claim Assistant is an internal **Motor Claims Resolution Assistant** for **Northstar Assurance**. It combines grounded hybrid RAG over synthetic policies, SOPs, and historical claims, deterministic Python business tools, a multi-agent LangGraph workflow with human-in-the-loop (HITL) review, in-memory caching, observability, and a FastAPI service layer. It operates strictly as decision support and never autonomously approves, rejects, or settles a claim.

```mermaid
flowchart TD
    Req["User / FastAPI Request (prompt, role, session_id, claim_id)"] --> Guard["Input Guardrail (length & injection check)"]
    Guard --> Orch["Orchestrator Agent (System Prompt & Structured Routing)"]

    Orch -->|"general chat / greetings / policy & SOP Q&A"| Chat["Chat Sub-Agent: chat_agent (System Prompt + bind_tools)"]
    Orch -->|"claim assessment / CLM-XXXX"| Assess["Assessment Sub-Agent: assessment_agent (System Prompt + bind_tools)"]

    Chat -->|"Decides if/when to call tool (no tool for 'hi', RAG for policy/SOP)"| ChatTools["tool_search_knowledge (Hybrid RAG) + Citation Filter"]

    Assess -->|"Deterministic checks and bounded evidence search"| AssessTools["Claim, policy and estimate tools + tool_search_knowledge"]
    Assess -->|"when assessment ready"| HITL["human_review (LangGraph interrupt) -> SQLite Reviews & Audit"]
```

---

## 2. Package & Module Layout ([App-Backend/src/claim_assistant/](./src/claim_assistant/))

| Module | Responsibility | Key Files |
|---|---|---|
| [`config/`](./src/claim_assistant/config/) | Settings, root `.env` loading, SQLite/Chroma connections, structured logging | [`settings.py`](./src/claim_assistant/config/settings.py), [`database.py`](./src/claim_assistant/config/database.py), [`logging_config.py`](./src/claim_assistant/config/logging_config.py) |
| [`schemas/`](./src/claim_assistant/schemas/) | Pydantic models for API, agents, claims, documents, tools, assessment, and reviews | [`api.py`](./src/claim_assistant/schemas/api.py), [`agents.py`](./src/claim_assistant/schemas/agents.py), [`assessment.py`](./src/claim_assistant/schemas/assessment.py), [`claims.py`](./src/claim_assistant/schemas/claims.py), [`documents.py`](./src/claim_assistant/schemas/documents.py), [`review.py`](./src/claim_assistant/schemas/review.py), [`tools.py`](./src/claim_assistant/schemas/tools.py) |
| [`ingestion/`](./src/claim_assistant/ingestion/) | PDF/TXT loading, text normalisation, metadata validation, chunking, Chroma indexing | [`loaders.py`](./src/claim_assistant/ingestion/loaders.py), [`normalizer.py`](./src/claim_assistant/ingestion/normalizer.py), [`metadata.py`](./src/claim_assistant/ingestion/metadata.py), [`chunking.py`](./src/claim_assistant/ingestion/chunking.py), [`indexer.py`](./src/claim_assistant/ingestion/indexer.py) |
| [`retrieval/`](./src/claim_assistant/retrieval/) | Hybrid retrieval (Dense + BM25 + RRF `k=60`) and fail-closed role metadata filtering | [`dense.py`](./src/claim_assistant/retrieval/dense.py), [`lexical.py`](./src/claim_assistant/retrieval/lexical.py), [`fusion.py`](./src/claim_assistant/retrieval/fusion.py), [`filters.py`](./src/claim_assistant/retrieval/filters.py), [`retriever.py`](./src/claim_assistant/retrieval/retriever.py) |
| [`cache/`](./src/claim_assistant/cache/) | Lightweight in-memory retrieval caching | [`retrieval_cache.py`](./src/claim_assistant/cache/retrieval_cache.py) |
| [`rag/`](./src/claim_assistant/rag/) | Grounded prompts, citation extraction, Gemini answer generation, RAG chain | [`prompts.py`](./src/claim_assistant/rag/prompts.py), [`citations.py`](./src/claim_assistant/rag/citations.py), [`answer_generator.py`](./src/claim_assistant/rag/answer_generator.py), [`chain.py`](./src/claim_assistant/rag/chain.py) |
| [`tools/`](./src/claim_assistant/tools/) | Deterministic claim, policy coverage, repair estimate, and knowledge tools + tool nodes | [`claims.py`](./src/claim_assistant/tools/claims.py), [`policy.py`](./src/claim_assistant/tools/policy.py), [`estimates.py`](./src/claim_assistant/tools/estimates.py), [`knowledge.py`](./src/claim_assistant/tools/knowledge.py), [`tool_nodes.py`](./src/claim_assistant/tools/tool_nodes.py) |
| [`agents/`](./src/claim_assistant/agents/) | Non-deterministic LangGraph orchestrator, chat & assessment ReAct sub-agents, guardrails, and ADK benchmark | [`guardrails.py`](./src/claim_assistant/agents/guardrails.py), [`react_loop.py`](./src/claim_assistant/agents/react_loop.py), [`chat_agent/`](./src/claim_assistant/agents/chat_agent/), [`assessment_agent/`](./src/claim_assistant/agents/assessment_agent/), [`orchestrator_agent/`](./src/claim_assistant/agents/orchestrator_agent/), [`adk_benchmark.py`](./src/claim_assistant/agents/adk_benchmark.py) |
| [`services/`](./src/claim_assistant/services/) | Application service wrappers mediating API routes, graphs, and repositories | [`knowledge_service.py`](./src/claim_assistant/services/knowledge_service.py), [`claim_service.py`](./src/claim_assistant/services/claim_service.py), [`review_service.py`](./src/claim_assistant/services/review_service.py) |
| [`repositories/`](./src/claim_assistant/repositories/) | JSON seed-data readers and SQLite persistence for reviews, audit events, and threads | [`claims_repository.py`](./src/claim_assistant/repositories/claims_repository.py), [`policies_repository.py`](./src/claim_assistant/repositories/policies_repository.py), [`review_repository.py`](./src/claim_assistant/repositories/review_repository.py), [`audit_repository.py`](./src/claim_assistant/repositories/audit_repository.py), [`thread_repository.py`](./src/claim_assistant/repositories/thread_repository.py) |
| [`observability/`](./src/claim_assistant/observability/) | Retry/latency tracing, audit logging helpers, and NDJSON progress events | [`tracing.py`](./src/claim_assistant/observability/tracing.py), [`audit.py`](./src/claim_assistant/observability/audit.py), [`progress_events.py`](./src/claim_assistant/observability/progress_events.py) |
| [`api/`](./src/claim_assistant/api/) | FastAPI app factory, `X-Correlation-Id` middleware, error handlers, dependencies, routes | [`main.py`](./src/claim_assistant/api/main.py), [`dependencies.py`](./src/claim_assistant/api/dependencies.py), [`routes/`](./src/claim_assistant/api/routes/) |

---

## 3. Data & Storage Architecture

### Repository Data ([App-Backend/data/](./data/))
| Folder | Purpose | Contents |
|---|---|---|
| [`data/raw/`](./data/raw/) | Unstructured synthetic RAG corpus | [`policies/`](./data/raw/policies/) (6 PDFs/TXTs), [`sops/`](./data/raw/sops/) (5 PDFs/TXTs), [`historical_claims/`](./data/raw/historical_claims/) (8 PDFs/TXTs) |
| [`data/metadata/`](./data/metadata/) | Corpus provenance | [`dataset_manifest.json`](./data/metadata/dataset_manifest.json), [`document_metadata.json`](./data/metadata/document_metadata.json) |
| [`data/seed_data/`](./data/seed_data/) | Structured claim/policy records (read directly by repositories) | [`claims.json`](./data/seed_data/claims.json), [`policies.json`](./data/seed_data/policies.json), [`coverage_rules.json`](./data/seed_data/coverage_rules.json), [`rate_card.json`](./data/seed_data/rate_card.json) |
| [`data/evaluation/`](./data/evaluation/) | Benchmarks & evaluation scenarios | [`rag_golden_questions.json`](./data/evaluation/rag_golden_questions.json), [`tool_test_cases.json`](./data/evaluation/tool_test_cases.json), [`claim_workflow_scenarios.json`](./data/evaluation/claim_workflow_scenarios.json) |
| `data/chroma/` | Runtime vector store (gitignored) | ChromaDB persistent files for collection `claim_assistant_knowledge_base` |

### Persistence Layer & Runtime Defaults
- **Model & Config Defaults ([`settings.py`](./src/claim_assistant/config/settings.py))**: Loads root `.env` (`GEMINI_API_KEY`, `GEMINI_CHAT_MODEL` defaulting to `gemini-3.5-flash-lite`, `GEMINI_EMBEDDING_MODEL` defaulting to `models/gemini-embedding-001`).
- **ChromaDB (`App-Backend/data/chroma/`, collection `claim_assistant_knowledge_base`)**: Stores chunk embeddings, chunk text, and required metadata (`document_id`, `source_type`, `title`, `effective_date`, `version`, `department`, `access_level`, `page`/`section`). Populated via [`scripts/ingest_all.py`](./scripts/ingest_all.py) (supports `--if-empty`) or `POST /documents/ingest`, using `chroma_write_lock` and `reset_chroma_client` in [`database.py`](./src/claim_assistant/config/database.py) to prevent concurrent write corruption.
- **SQLite (`App-Backend/storage/claim_assistant.db`, gitignored, WAL mode)**:
  - LangGraph checkpoint tables managed lazily via `SqliteSaver` (`get_checkpointer()` in [`database.py`](./src/claim_assistant/config/database.py)).
  - `review_requests` (managed by [`review_repository.py`](./src/claim_assistant/repositories/review_repository.py), auto-created on first access).
  - `audit_events` (managed by [`audit_repository.py`](./src/claim_assistant/repositories/audit_repository.py), auto-created on first access).
  - `threads` and `thread_messages` (managed by [`thread_repository.py`](./src/claim_assistant/repositories/thread_repository.py), auto-created on first access; deleting a thread removes its conversation checkpoint. Assessment runs have separate checkpoints so reviews retain their source).
- **Seed Data ([`claims_repository.py`](./src/claim_assistant/repositories/claims_repository.py), [`policies_repository.py`](./src/claim_assistant/repositories/policies_repository.py))**: Reads synthetic claims and policies directly from [`data/seed_data/`](./data/seed_data/).
- **Container Startup ([`compose.yaml`](../compose.yaml))**: Loads root `.env`, mounts `App-Backend/storage` and `App-Backend/data/chroma`, runs `ingest_all.py --if-empty` on boot, and starts `uvicorn` on port `8123` with a `/health` check.

---

## 4. Retrieval, Caching & Grounded RAG Pipeline

1. **Ingestion ([`ingestion/`](./src/claim_assistant/ingestion/))**: Loads PDFs/TXTs from [`data/raw/`](./data/raw/), normalises text, validates metadata against [`data/metadata/`](./data/metadata/), chunks documents, and indexes vectors into ChromaDB with deterministic IDs.
2. **Hybrid Retrieval ([`retrieval/`](./src/claim_assistant/retrieval/))**:
   - Combines dense vector similarity ([`dense.py`](./src/claim_assistant/retrieval/dense.py)) and BM25 lexical search ([`lexical.py`](./src/claim_assistant/retrieval/lexical.py)).
   - Merges ranked candidates with Reciprocal Rank Fusion ([`fusion.py`](./src/claim_assistant/retrieval/fusion.py), `k=60`) and enforces fail-closed role-based metadata filtering ([`filters.py`](./src/claim_assistant/retrieval/filters.py)).
3. **In-Memory Caching ([`cache/`](./src/claim_assistant/cache/))**: A bounded LRU caches query results, and lexical indexes are reused by collection, role, and source filters. Index writes invalidate the in-process caches.
4. **Grounded Generation ([`rag/`](./src/claim_assistant/rag/))**: Generates answers strictly from retrieved context via Gemini ([`answer_generator.py`](./src/claim_assistant/rag/answer_generator.py)), extracts structured citations ([`citations.py`](./src/claim_assistant/rag/citations.py)), filters out unused chunks and renumbers inline `[1]`, `[2]` references sequentially (`filter_citations_by_answer`), and abstains when evidence is insufficient.

---

## 5. Multi-Agent Orchestration & Human-in-the-Loop ([`agents/`](./src/claim_assistant/agents/))

- **Orchestrator ([`orchestrator_graph.py`](./src/claim_assistant/agents/orchestrator_agent/orchestrator_graph.py), [`prompts.py`](./src/claim_assistant/agents/orchestrator_agent/prompts.py))**:
  - Owns `ORCHESTRATOR_SYSTEM_PROMPT` and `ORCHESTRATOR_ROUTING_PROMPT`, passing the shared persona and grounding rules down to both sub-agents.
  - Runs `input_guardrail_node` first, then `route_node` (fast-paths explicit `claim_id` or `CLM-\d+` regex matches, otherwise invokes Gemini with `with_structured_output(RouteDecision, method="json_schema")` from [`schemas/agents.py`](./src/claim_assistant/schemas/agents.py)).
- **Guardrails & Shared ReAct Loop ([`guardrails.py`](./src/claim_assistant/agents/guardrails.py), [`react_loop.py`](./src/claim_assistant/agents/react_loop.py))**:
  - `guardrails.py` enforces prompt-injection & length validation (`MAX_PROMPT_LENGTH = 4000`), clamps `top_k` (`1..10`), sanitizes `source_types`, abstains when retrieved chunks lack citations (`enforce_grounding_guardrail`), and redacts API keys/PII (`redact_sensitive_output`).
  - `react_loop.py` tracks `step_count`, `consecutive_tool_errors` (forces finalization at `>= 2`), and `seen_tool_calls` (prevents duplicate tool-call loops), and extracts deduplicated RAG chunks/citations from `ToolMessage` payloads.
- **Chat Sub-Agent ([`chat_graph.py`](./src/claim_assistant/agents/chat_agent/chat_graph.py))**:
  - Non-deterministic ReAct loop (`prepare_chat` → `chat_agent` ↔ `chat_tools` → `force_finalize` / `finalize_chat`) with persistent `SqliteSaver` session history (`MemorySaver` can be injected in tests).
  - Binds `tool_search_knowledge` with `role`, `collection_name`, and default retrieval settings from trusted state so the LLM cannot override access control; skips retrieval for greetings/general chat and filters/renumbers used citations on finalization.
- **Assessment Sub-Agent ([`assessment_agent/`](./src/claim_assistant/agents/assessment_agent/))**:
  - Non-deterministic ReAct loop (`prepare_assessment_chat` → `assessment_agent` ↔ `assessment_tools` → `force_finalize` / `finalize_assessment` → `route_after_assessment` → `human_review`) bounded by `max_steps=10` in `ClaimAssessmentState` ([`state.py`](./src/claim_assistant/agents/assessment_agent/state.py)) with persistent `SqliteSaver` keyed by `thread_id`.
  - Loads the requested claim and computes coverage and the repair estimate before invoking the model. The model can search role-scoped evidence; Python computes the recommendation and pauses at `human_review_node` via LangGraph `interrupt` ([`nodes.py`](./src/claim_assistant/agents/assessment_agent/nodes.py), [`review_flow.py`](./src/claim_assistant/agents/assessment_agent/review_flow.py)).
- **Deterministic Tools ([`tools/`](./src/claim_assistant/tools/))**: Pydantic-typed tools (`get_claim_details`, `lookup_policy_coverage`, `calculate_repair_estimate`, knowledge search) with LangChain `@tool` wrappers ([`tool_nodes.py`](./src/claim_assistant/tools/tool_nodes.py)).
- **ADK Benchmark ([`adk_benchmark.py`](./src/claim_assistant/agents/adk_benchmark.py))**: Focused `google-adk` benchmark alongside the primary LangGraph workflows.

---

## 6. Service & FastAPI Layer ([`services/`](./src/claim_assistant/services/), [`api/`](./src/claim_assistant/api/))

- **Service Wrappers ([`services/`](./src/claim_assistant/services/))**: [`knowledge_service.py`](./src/claim_assistant/services/knowledge_service.py), [`claim_service.py`](./src/claim_assistant/services/claim_service.py), and [`review_service.py`](./src/claim_assistant/services/review_service.py) wrap Phase 1 modules with structured error handling, idempotency, and progress event streaming.
- **Middleware & Error Handling ([`api/main.py`](./src/claim_assistant/api/main.py))**:
  - Injects/propagates `X-Correlation-Id` and logs method, path, status, and duration.
  - Normalises `HTTPException`, `RequestValidationError`, and unhandled exceptions into JSON `{error_code, message, ...}` payloads.
- **Dependencies ([`api/dependencies.py`](./src/claim_assistant/api/dependencies.py))**: Extracts trusted `role` and `session_id` headers, enforces reviewer permissions on decision routes, and maps service errors to HTTP status codes.

### API Endpoints
| Method & Path | Purpose | Route Module |
|---|---|---|
| `GET /health` | Checks SQLite and ChromaDB readiness | [`api/main.py`](./src/claim_assistant/api/main.py) |
| `POST /documents/ingest` | Runs document ingestion (full corpus or specific `document_id`) | [`routes/documents.py`](./src/claim_assistant/api/routes/documents.py) |
| `POST /knowledge/query` | Role-filtered hybrid RAG Q&A with citations | [`routes/knowledge.py`](./src/claim_assistant/api/routes/knowledge.py) |
| `GET /claims` | Lists seeded claims | [`routes/claims.py`](./src/claim_assistant/api/routes/claims.py) |
| `GET /claims/{claim_id}` | Fetches claim details | [`routes/claims.py`](./src/claim_assistant/api/routes/claims.py) |
| `POST /claims/{claim_id}/preliminary-assessment` | Runs claim assessment (JSON or NDJSON `stream=true`) | [`routes/claims.py`](./src/claim_assistant/api/routes/claims.py) |
| `POST /claims/{claim_id}/submit-for-review` | Submits a paused assessment for review by its `assessment_id` (idempotent) | [`routes/claims.py`](./src/claim_assistant/api/routes/claims.py) |
| `GET /reviews` | Lists review requests (optional `status` filter) | [`routes/reviews.py`](./src/claim_assistant/api/routes/reviews.py) |
| `GET /reviews/{review_id}` | Fetches review request details | [`routes/reviews.py`](./src/claim_assistant/api/routes/reviews.py) |
| `POST /reviews/{review_id}/decision` | Records reviewer `approve`, `reject`, or `request_more_information` | [`routes/reviews.py`](./src/claim_assistant/api/routes/reviews.py) |
| `GET /cases/{case_id}/audit` | Returns the append-only audit timeline for a case | [`routes/audit.py`](./src/claim_assistant/api/routes/audit.py) |
| `GET/POST /threads` | Lists recent chat/assessment threads or creates a new thread | [`routes/threads.py`](./src/claim_assistant/api/routes/threads.py) |
| `GET/PATCH/DELETE /threads/{thread_id}` | Fetches, updates metadata for, or deletes a thread (and its checkpoint) | [`routes/threads.py`](./src/claim_assistant/api/routes/threads.py) |
| `GET/POST /threads/{thread_id}/messages` | Lists or appends persisted messages for a thread | [`routes/threads.py`](./src/claim_assistant/api/routes/threads.py) |

---

## 7. Observability & Testing

### Observability & Reliability

Each assessment has its own graph run. The review stores the run, checkpoint, and interrupt IDs, and records the decision and audit event in one SQLite transaction before resuming the graph. If finalization fails, retrying the same decision can finish the review. Older pending reviews without a checkpoint link require a new assessment and submission.

The backend tracks requests end-to-end by propagating an `X-Correlation-Id` header and logging latency/status in [`api/main.py`](./src/claim_assistant/api/main.py). Gemini chat and embedding requests use a 15-second timeout per attempt and up to two SDK retries. Knowledge and assessment streams return a terminal `failed` event with a stable public error when a provider call fails.

For workflow transparency, [`observability/progress_events.py`](./src/claim_assistant/observability/progress_events.py) converts LangGraph node updates into NDJSON stream events (`claim_loaded` through `review_required` / `completed` / `failed`), while [`observability/audit.py`](./src/claim_assistant/observability/audit.py) logs tool calls into the append-only `audit_events` SQLite table for `/cases/{case_id}/audit`.

### Testing & Evaluation

Tests under [`tests/`](./tests/) are split into three layers:

1. **Unit ([`tests/unit/`](./tests/unit/))** — Fast, offline checks for caching, chunking, citation filtering/renumbering, role filters, input/output guardrails, `MemorySaver` isolation, deterministic tools, services, observability, and the ADK benchmark.
2. **Integration ([`tests/integration/`](./tests/integration/))** — End-to-end wiring across ChromaDB retrieval, LangGraph claim/orchestrator workflows, HITL review persistence, and FastAPI routes/streaming ([`test_rag_api.py`](./tests/integration/test_rag_api.py)).
3. **Evaluation ([`tests/evaluation/`](./tests/evaluation/))** — Automated quality benchmarks for retrieval, grounded answers/abstention, and full claim workflows against [`data/evaluation/`](./data/evaluation/).

---

## 8. Conclusion

Claim Assistant's backend separates retrieval, deterministic business rules, agentic orchestration, and HTTP delivery into small, testable layers while keeping human reviewers in final control of every claim outcome. This keeps policy reasoning grounded, tool calculations reproducible, and every decision traceable from request to audit log.
