# KnowledgeHub — Backend System Architecture

## 1. System Overview

KnowledgeHub is an internal **Motor Claims Resolution Assistant** for **Northstar Assurance**. It combines grounded hybrid RAG over synthetic policies, SOPs, and historical claims, deterministic Python business tools, a multi-agent LangGraph workflow with human-in-the-loop (HITL) review, in-memory caching, observability, and a FastAPI service layer. It operates strictly as decision support and never autonomously approves, rejects, or settles a claim.

---

## 2. Package & Module Layout ([App-Backend/src/knowledge_hub/](./src/knowledge_hub/))

| Module | Responsibility | Key Files |
|---|---|---|
| [`config/`](./src/knowledge_hub/config/) | Settings, root `.env` loading, SQLite/Chroma connections, structured logging | [`settings.py`](./src/knowledge_hub/config/settings.py), [`database.py`](./src/knowledge_hub/config/database.py), [`logging_config.py`](./src/knowledge_hub/config/logging_config.py) |
| [`schemas/`](./src/knowledge_hub/schemas/) | Pydantic models for API, claims, documents, tools, assessment, and reviews | [`api.py`](./src/knowledge_hub/schemas/api.py), [`assessment.py`](./src/knowledge_hub/schemas/assessment.py), [`claims.py`](./src/knowledge_hub/schemas/claims.py), [`documents.py`](./src/knowledge_hub/schemas/documents.py), [`review.py`](./src/knowledge_hub/schemas/review.py), [`tools.py`](./src/knowledge_hub/schemas/tools.py) |
| [`ingestion/`](./src/knowledge_hub/ingestion/) | PDF/TXT loading, text normalisation, metadata validation, chunking, Chroma indexing | [`loaders.py`](./src/knowledge_hub/ingestion/loaders.py), [`normalizer.py`](./src/knowledge_hub/ingestion/normalizer.py), [`metadata.py`](./src/knowledge_hub/ingestion/metadata.py), [`chunking.py`](./src/knowledge_hub/ingestion/chunking.py), [`indexer.py`](./src/knowledge_hub/ingestion/indexer.py) |
| [`retrieval/`](./src/knowledge_hub/retrieval/) | Hybrid retrieval (Dense + BM25 + RRF `k=60`) and fail-closed role metadata filtering | [`dense.py`](./src/knowledge_hub/retrieval/dense.py), [`lexical.py`](./src/knowledge_hub/retrieval/lexical.py), [`fusion.py`](./src/knowledge_hub/retrieval/fusion.py), [`filters.py`](./src/knowledge_hub/retrieval/filters.py), [`retriever.py`](./src/knowledge_hub/retrieval/retriever.py) |
| [`cache/`](./src/knowledge_hub/cache/) | Lightweight in-memory retrieval caching | [`retrieval_cache.py`](./src/knowledge_hub/cache/retrieval_cache.py) |
| [`rag/`](./src/knowledge_hub/rag/) | Grounded prompts, citation extraction, Gemini answer generation, RAG chain | [`prompts.py`](./src/knowledge_hub/rag/prompts.py), [`citations.py`](./src/knowledge_hub/rag/citations.py), [`answer_generator.py`](./src/knowledge_hub/rag/answer_generator.py), [`chain.py`](./src/knowledge_hub/rag/chain.py) |
| [`tools/`](./src/knowledge_hub/tools/) | Deterministic claim, policy coverage, repair estimate, and knowledge tools + tool nodes | [`claims.py`](./src/knowledge_hub/tools/claims.py), [`policy.py`](./src/knowledge_hub/tools/policy.py), [`estimates.py`](./src/knowledge_hub/tools/estimates.py), [`knowledge.py`](./src/knowledge_hub/tools/knowledge.py), [`tool_nodes.py`](./src/knowledge_hub/tools/tool_nodes.py) |
| [`agents/`](./src/knowledge_hub/agents/) | LangGraph Chat, claim assessment (HITL), orchestrator graphs, and ADK benchmark | [`chat_agent/`](./src/knowledge_hub/agents/chat_agent/), [`assessment_agent/`](./src/knowledge_hub/agents/assessment_agent/), [`orchestrator_agent/`](./src/knowledge_hub/agents/orchestrator_agent/), [`adk_benchmark.py`](./src/knowledge_hub/agents/adk_benchmark.py) |
| [`services/`](./src/knowledge_hub/services/) | Application service wrappers mediating API routes, graphs, and repositories | [`knowledge_service.py`](./src/knowledge_hub/services/knowledge_service.py), [`claim_service.py`](./src/knowledge_hub/services/claim_service.py), [`review_service.py`](./src/knowledge_hub/services/review_service.py) |
| [`repositories/`](./src/knowledge_hub/repositories/) | JSON seed-data readers and SQLite persistence for reviews and audit events | [`claims_repository.py`](./src/knowledge_hub/repositories/claims_repository.py), [`policies_repository.py`](./src/knowledge_hub/repositories/policies_repository.py), [`review_repository.py`](./src/knowledge_hub/repositories/review_repository.py), [`audit_repository.py`](./src/knowledge_hub/repositories/audit_repository.py) |
| [`observability/`](./src/knowledge_hub/observability/) | Retry/latency tracing, audit logging helpers, and NDJSON progress events | [`tracing.py`](./src/knowledge_hub/observability/tracing.py), [`audit.py`](./src/knowledge_hub/observability/audit.py), [`progress_events.py`](./src/knowledge_hub/observability/progress_events.py) |
| [`api/`](./src/knowledge_hub/api/) | FastAPI app factory, `X-Correlation-Id` middleware, error handlers, dependencies, routes | [`main.py`](./src/knowledge_hub/api/main.py), [`dependencies.py`](./src/knowledge_hub/api/dependencies.py), [`routes/`](./src/knowledge_hub/api/routes/) |

---

## 3. Data & Storage Architecture

### Repository Data ([App-Backend/data/](./data/))
| Folder | Purpose | Contents |
|---|---|---|
| [`data/raw/`](./data/raw/) | Unstructured synthetic RAG corpus | [`policies/`](./data/raw/policies/) (6 PDFs/TXTs), [`sops/`](./data/raw/sops/) (5 PDFs/TXTs), [`historical_claims/`](./data/raw/historical_claims/) (8 PDFs/TXTs) |
| [`data/metadata/`](./data/metadata/) | Corpus provenance | [`dataset_manifest.json`](./data/metadata/dataset_manifest.json), [`document_metadata.json`](./data/metadata/document_metadata.json) |
| [`data/seed_data/`](./data/seed_data/) | Structured claim/policy records (read directly by repositories) | [`claims.json`](./data/seed_data/claims.json), [`policies.json`](./data/seed_data/policies.json), [`coverage_rules.json`](./data/seed_data/coverage_rules.json), [`rate_card.json`](./data/seed_data/rate_card.json) |
| [`data/evaluation/`](./data/evaluation/) | Benchmarks & evaluation scenarios | [`rag_golden_questions.json`](./data/evaluation/rag_golden_questions.json), [`tool_test_cases.json`](./data/evaluation/tool_test_cases.json), [`claim_workflow_scenarios.json`](./data/evaluation/claim_workflow_scenarios.json) |
| `data/chroma/` | Runtime vector store (gitignored) | ChromaDB persistent files for collection `knowledgehub_claims` |

### Persistence Layer & Runtime Defaults
- **Model & Config Defaults ([`settings.py`](./src/knowledge_hub/config/settings.py))**: Loads root `.env` (`GEMINI_API_KEY`, `GEMINI_CHAT_MODEL` defaulting to `gemini-3.5-flash-lite`, `GEMINI_EMBEDDING_MODEL` defaulting to `models/gemini-embedding-001`).
- **ChromaDB (`App-Backend/data/chroma/`, collection `knowledgehub_claims`)**: Stores chunk embeddings, chunk text, and required metadata (`document_id`, `source_type`, `title`, `effective_date`, `version`, `department`, `access_level`, `page`/`section`). Populated via [`scripts/ingest_all.py`](./scripts/ingest_all.py) (supports `--if-empty`) or `POST /documents/ingest`, using `chroma_write_lock` and `reset_chroma_client` in [`database.py`](./src/knowledge_hub/config/database.py) to prevent concurrent write corruption.
- **SQLite (`App-Backend/storage/knowledgehub.db`, gitignored)**:
  - `review_requests` (managed by [`review_repository.py`](./src/knowledge_hub/repositories/review_repository.py), auto-created on first access).
  - `audit_events` (managed by [`audit_repository.py`](./src/knowledge_hub/repositories/audit_repository.py), auto-created on first access).
- **Seed Data ([`claims_repository.py`](./src/knowledge_hub/repositories/claims_repository.py), [`policies_repository.py`](./src/knowledge_hub/repositories/policies_repository.py))**: Reads synthetic claims and policies directly from [`data/seed_data/`](./data/seed_data/).
- **Container Startup ([`compose.yaml`](../compose.yaml))**: Loads root `.env`, mounts `App-Backend/storage` and `App-Backend/data/chroma`, runs `ingest_all.py --if-empty` on boot, and starts `uvicorn` on port `8123` with a `/health` check.

---

## 4. Retrieval, Caching & Grounded RAG Pipeline

1. **Ingestion ([`ingestion/`](./src/knowledge_hub/ingestion/))**: Loads PDFs/TXTs from [`data/raw/`](./data/raw/), normalises text, validates metadata against [`data/metadata/`](./data/metadata/), chunks documents, and indexes vectors into ChromaDB with deterministic IDs.
2. **Hybrid Retrieval ([`retrieval/`](./src/knowledge_hub/retrieval/))**:
   - Combines dense vector similarity ([`dense.py`](./src/knowledge_hub/retrieval/dense.py)) and BM25 lexical search ([`lexical.py`](./src/knowledge_hub/retrieval/lexical.py)).
   - Merges ranked candidates with Reciprocal Rank Fusion ([`fusion.py`](./src/knowledge_hub/retrieval/fusion.py), `k=60`) and enforces fail-closed role-based metadata filtering ([`filters.py`](./src/knowledge_hub/retrieval/filters.py)).
3. **In-Memory Caching ([`cache/`](./src/knowledge_hub/cache/))**: Caches retrieval outputs in memory via [`retrieval_cache.py`](./src/knowledge_hub/cache/retrieval_cache.py).
4. **Grounded Generation ([`rag/`](./src/knowledge_hub/rag/))**: Generates answers strictly from retrieved context via Gemini ([`answer_generator.py`](./src/knowledge_hub/rag/answer_generator.py)), extracts structured citations ([`citations.py`](./src/knowledge_hub/rag/citations.py)), and abstains when evidence is insufficient.

---

## 5. Multi-Agent Orchestration & Human-in-the-Loop ([`agents/`](./src/knowledge_hub/agents/))

```mermaid
flowchart LR
    API["FastAPI Routes / Services"] --> Orch["Orchestrator Graph"]
    Orch -->|Policy / SOP / Chat| Chat["Chat Graph (Hybrid RAG + Citations)"]
    Orch -->|Claim Case| Assess["Assessment Graph (ClaimAssessmentState)"]
    Assess --> Tools["Deterministic Tools (claims, policy, estimates, knowledge)"]
    Assess -->|HITL Checkpoint| Review["Review Flow & SQLite review_requests"]
    Review -->|Reviewer Decision| Audit["SQLite audit_events"]
```

- **Orchestrator ([`orchestrator_graph.py`](./src/knowledge_hub/agents/orchestrator_agent/orchestrator_graph.py))**: Routes incoming requests between knowledge chat ([`chat_graph.py`](./src/knowledge_hub/agents/chat_agent/chat_graph.py)) and claim assessment ([`assessment_graph.py`](./src/knowledge_hub/agents/assessment_agent/assessment_graph.py)).
- **Chat Agent ([`chat_graph.py`](./src/knowledge_hub/agents/chat_agent/chat_graph.py))**: Executes hybrid RAG retrieval and grounded answer generation with citations.
- **Assessment Agent ([`assessment_agent/`](./src/knowledge_hub/agents/assessment_agent/))**:
  - **Graph Flow**: `load_claim_node` → `route_after_load` → `check_policy_node` → `retrieve_evidence_node` → `calculate_estimate_node` → `prepare_assessment_node` → `route_after_assessment` → `human_review_node` ([`nodes.py`](./src/knowledge_hub/agents/assessment_agent/nodes.py), [`routing.py`](./src/knowledge_hub/agents/assessment_agent/routing.py)), bounded by `max_steps` in `ClaimAssessmentState` ([`state.py`](./src/knowledge_hub/agents/assessment_agent/state.py)) with `MemorySaver` keyed by `thread_id`.
  - **Specialist Stages ([`assessment_graph.py`](./src/knowledge_hub/agents/assessment_agent/assessment_graph.py))**: `analyze_policy_findings` and `analyze_evidence_findings` synthesize grounded specialist notes from retrieved chunks, and `coordinate_assessment` sets the recommendation (`ready_for_human_review`, `needs_information`, or `needs_review`) before HITL handoff ([`review_flow.py`](./src/knowledge_hub/agents/assessment_agent/review_flow.py)).
- **Deterministic Tools ([`tools/`](./src/knowledge_hub/tools/))**: Pydantic-typed tools (`get_claim_details`, `lookup_policy_coverage`, `calculate_repair_estimate`, knowledge search) with Gemini function-calling integration ([`tool_nodes.py`](./src/knowledge_hub/tools/tool_nodes.py)).
- **ADK Benchmark ([`adk_benchmark.py`](./src/knowledge_hub/agents/adk_benchmark.py))**: Focused `google-adk` benchmark alongside the primary LangGraph workflows.

---

## 6. Service & FastAPI Layer ([`services/`](./src/knowledge_hub/services/), [`api/`](./src/knowledge_hub/api/))

- **Service Wrappers ([`services/`](./src/knowledge_hub/services/))**: [`knowledge_service.py`](./src/knowledge_hub/services/knowledge_service.py), [`claim_service.py`](./src/knowledge_hub/services/claim_service.py), and [`review_service.py`](./src/knowledge_hub/services/review_service.py) wrap Phase 1 modules with structured error handling, idempotency, and progress event streaming.
- **Middleware & Error Handling ([`api/main.py`](./src/knowledge_hub/api/main.py))**:
  - Injects/propagates `X-Correlation-Id` and logs method, path, status, and duration.
  - Normalises `HTTPException`, `RequestValidationError`, and unhandled exceptions into JSON `{error_code, message, ...}` payloads.
- **Dependencies ([`api/dependencies.py`](./src/knowledge_hub/api/dependencies.py))**: Extracts trusted `role` and `session_id` headers, enforces reviewer permissions on decision routes, and maps service errors to HTTP status codes.

### API Endpoints
| Method & Path | Purpose | Route Module |
|---|---|---|
| `GET /health` | Checks SQLite and ChromaDB readiness | [`api/main.py`](./src/knowledge_hub/api/main.py) |
| `POST /documents/ingest` | Runs document ingestion (full corpus or specific `document_id`) | [`routes/documents.py`](./src/knowledge_hub/api/routes/documents.py) |
| `POST /knowledge/query` | Role-filtered hybrid RAG Q&A with citations | [`routes/knowledge.py`](./src/knowledge_hub/api/routes/knowledge.py) |
| `GET /claims` | Lists seeded claims | [`routes/claims.py`](./src/knowledge_hub/api/routes/claims.py) |
| `GET /claims/{claim_id}` | Fetches claim details | [`routes/claims.py`](./src/knowledge_hub/api/routes/claims.py) |
| `POST /claims/{claim_id}/preliminary-assessment` | Runs claim assessment (JSON or NDJSON `stream=true`) | [`routes/claims.py`](./src/knowledge_hub/api/routes/claims.py) |
| `POST /claims/{claim_id}/submit-for-review` | Submits assessment for human review (idempotent) | [`routes/claims.py`](./src/knowledge_hub/api/routes/claims.py) |
| `GET /reviews` | Lists review requests (optional `status` filter) | [`routes/reviews.py`](./src/knowledge_hub/api/routes/reviews.py) |
| `GET /reviews/{review_id}` | Fetches review request details | [`routes/reviews.py`](./src/knowledge_hub/api/routes/reviews.py) |
| `POST /reviews/{review_id}/decision` | Records reviewer `approve`, `override` (with reason), or `request_more_information` | [`routes/reviews.py`](./src/knowledge_hub/api/routes/reviews.py) |
| `GET /cases/{case_id}/audit` | Returns the append-only audit timeline for a case | [`routes/audit.py`](./src/knowledge_hub/api/routes/audit.py) |

---

## 7. Observability & Testing

### Observability & Reliability

The backend tracks requests end-to-end by propagating an `X-Correlation-Id` header and logging latency/status in [`api/main.py`](./src/knowledge_hub/api/main.py). External model and service calls are wrapped in [`observability/tracing.py`](./src/knowledge_hub/observability/tracing.py) with explicit timeouts, up to 2 transient retries, and a `citation_only_fallback` when Gemini is unavailable.

For workflow transparency, [`observability/progress_events.py`](./src/knowledge_hub/observability/progress_events.py) converts LangGraph node updates into NDJSON stream events (`claim_loaded` through `review_required` / `completed` / `failed`), while [`observability/audit.py`](./src/knowledge_hub/observability/audit.py) logs tool calls into the append-only `audit_events` SQLite table for `/cases/{case_id}/audit`.

### Testing & Evaluation

Tests under [`tests/`](./tests/) are split into three layers:

1. **Unit ([`tests/unit/`](./tests/unit/))** — Fast, offline checks for caching, chunking, role filters, `MemorySaver` isolation, deterministic tools, services, observability, and the ADK benchmark.
2. **Integration ([`tests/integration/`](./tests/integration/))** — End-to-end wiring across ChromaDB retrieval, LangGraph claim/orchestrator workflows, HITL review persistence, and FastAPI routes/streaming ([`test_rag_api.py`](./tests/integration/test_rag_api.py)).
3. **Evaluation ([`tests/evaluation/`](./tests/evaluation/))** — Automated quality benchmarks for retrieval, grounded answers/abstention, and full claim workflows against [`data/evaluation/`](./data/evaluation/).

---

## 8. Conclusion

KnowledgeHub's backend separates retrieval, deterministic business rules, agentic orchestration, and HTTP delivery into small, testable layers while keeping human reviewers in final control of every claim outcome. This keeps policy reasoning grounded, tool calculations reproducible, and every decision traceable from request to audit log.
