# Claim Assistant Incremental Project Roadmap

> **Assignments Reference:** See [ASSIGNMENTS_OVERVIEW.md](./App-Backend/notebooks/ASSIGNMENTS_OVERVIEW.md) for the daily assignment index, per-day takeaways, and the winning architecture carried into the incremental project.

## Scenario & Scope

Build **Claim Assistant**, an internal **Motor Claims Resolution Assistant** for fictional insurer **Northstar Assurance**. Claims officers currently search policy wording, operating procedures, and historical case summaries manually. Claim Assistant brings those sources together, answers questions with citations, retrieves structured claim information, checks deterministic policy rules, calculates indicative repair estimates, and prepares a preliminary assessment for a human reviewer.

- **Decision support only:** Claim Assistant must never autonomously approve, reject, or settle a real insurance claim.
- **Synthetic data only:** All documents, people, policies, claims, and rates must be synthetic. Do not use real customer PII.
- **One evolving repository:** Extend `App-Backend/src/` and `App-Backend/tests/` directly. The earlier `notebooks/` are reference experiments only and are not part of the Claim Assistant application.
- **Vector store:** ChromaDB is the only vector database in scope (do not use `pgvector`).

---

## Build Sequence (3 Phases)

1. **Phase 1 — Core AI, RAG & Agentic Modules (`App-Backend/src/` & `tests/`):** Build and test the reusable Python modules for ingestion, hybrid retrieval, deterministic business tools, LangGraph workflows, specialist agents with human-in-the-loop pause/resume, MCP integration, reliability/streaming, and evaluation—ready to be imported by FastAPI.
2. **Phase 2 — FastAPI Backend (`App-Backend/src/api/`):** Wrap the Phase 1 modules in a clean REST + streaming FastAPI layer with role/session context, Pydantic schemas, and API integration tests.
3. **Phase 3 — Streamlit Frontend UI:** Build a Streamlit application on top of the FastAPI backend for Claims Officers, Human Reviewers, and Audit/Evaluation inspection.

---

## Validated Notebook Findings & Winning Architecture

From the daily notebook experiments in [ASSIGNMENTS_OVERVIEW.md](./App-Backend/notebooks/ASSIGNMENTS_OVERVIEW.md), the following validated patterns are carried forward into Claim Assistant:

1. **Retrieval & Ingestion (Days 32–34):**
   - Use **recursive/semantic chunking** with **normalized metadata** and persistent **ChromaDB** storage.
   - Use **Hybrid Retrieval (Dense + BM25) with Reciprocal Rank Fusion (`k=60`)** and **cross-encoder reranking** as the default retrieval pipeline, paired with **fail-closed role-based metadata filtering**, **history-aware query rewriting** for follow-ups, and **lightweight GraphRAG** relationship expansion.
2. **Agent Orchestration & State (Days 35–37):**
   - Standardize on **LangGraph** with `TypedDict` state, reducers, **Pydantic-typed tools**, and **bounded step limits** (`max_steps`) for deterministic termination.
   - Use **supervisor-to-specialist routing** with **LangGraph `interrupt`/checkpointing** for human-in-the-loop approval and isolated `thread_id` sessions.
3. **Tooling, Reliability & Streaming (Days 38–39):**
   - Expose reusable domain tools via **FastMCP** where externalized, and guard all tool/LLM calls with **retries, timeouts, fallbacks, and idempotency**.
   - Stream progress events via LangGraph `stream_mode="updates"` and benchmark against a focused **Google ADK** proof of concept.
4. **Evaluation & Production Readiness (Day 40):**
   - Gate every incremental change with an **automated evaluation & regression suite** (covering normal, edge, unanswerable, and failure/escalation cases) and maintain clear architecture/runbook documentation.

---

## Phase 1 — Core AI, RAG & Agentic Modules (`App-Backend/src/` & `tests/`)

All Phase 1 modules are pure Python (no FastAPI dependency) and can be imported and tested directly via `pytest` or Python scripts before Phase 2 wraps them in HTTP endpoints.

### Synthetic Corpus & Required Metadata
- **6 policy documents:** comprehensive motor, third-party-only, own-damage, theft/fire, deductibles/depreciation, effective dates/renewal/cancellation.
- **5 SOPs:** claim registration, accident evidence/photos, surveyor assignment, estimate validation, escalation/fraud indicators.
- **8 historical claim summaries:** varied claim/damage/policy types, outcomes, reason summaries, and repair amount bands (contextual examples only, not binding policy rules).
- **10 structured claims** (JSON/SQLite): active, pending documents, under review, and closed claims, including one expired-policy case and one missing-evidence case.
- **Required chunk metadata:** `document_id`, `source_type`, `title`, `effective_date` (ISO), `version`, `department`, `access_level`, plus `page` or `section` where available.

### 1. Ingestion & ChromaDB (`src/ingestion/`)
- Loaders for PDF, DOCX, TXT/Markdown, text normalisation, and empty/unreadable file reporting.
- Strict metadata validation (reject missing required metadata rather than inventing dates).
- Recursive/semantic chunking + Gemini embeddings persisted in ChromaDB collection `claim_assistant_knowledge_base` with deterministic IDs (`{document_id}-chunk-{index}`) and safe re-ingestion (no duplicates).
- **Required functions:** `load_documents()`, `normalise_documents()`, `validate_metadata()`, `chunk_documents()`, `index_documents()`, `reindex_document(document_id)`, `get_ingestion_report()`.

### 2. Hybrid Retrieval, Filters, Conversational Context & GraphRAG (`src/retrieval/`, `src/rag/`)
- **Default retrieval pipeline:** Dense (ChromaDB top 8) + BM25 (top 8) -> Reciprocal Rank Fusion (`k=60`, top 8) -> Cross-Encoder Reranker (top 5).
- **Grounded generation:** Answer only from supplied context, cite `document_id` and `section`/`page`, distinguish policy/SOP/historical case, and abstain when evidence is insufficient.
- **Enterprise access & session isolation:** Fail-closed role filters (`claims_officer` vs `claims_reviewer`) applied before context reaches Gemini; query contextualiser for multi-turn follow-ups; isolated `session_id` histories.
- **Lightweight GraphRAG:** JSON/NetworkX entity-relationship graph (>=10 entities, >=12 edges) with `find_related_entities(entity_name)` for one-hop query expansion while preserving access filters.

### 3. Deterministic Business Tools (`src/tools/`)
- **`get_claim_details(claim_id: str)`:** Returns claim record or `{"ok": false, "error_code": "CLAIM_NOT_FOUND"}`.
- **`lookup_policy_coverage(policy_number: str, incident_date: str, damage_type: str)`:** Deterministic Python decision table returning policy-active-on-date, `coverage_result` (`covered`, `not_covered`, `needs_review`), clause IDs, exclusions checked, rule IDs, and explanation.
- **`calculate_repair_estimate(damage_type: str, vehicle_type: str, severity: str)`:** Deterministic rate-card calculation (`data/seed_data/rate_card.json`) returning line items, parts, labour, tax, total, currency, and assumptions.
- Pydantic request validation, Gemini function-calling adapter, and structured tool logging (name, args, status, duration, error code; never secrets).

### 4. LangGraph Workflow, Specialists & Human-in-the-Loop (`src/workflows/`, `src/agents/`, `src/memory/`)
- **State & Nodes:** `ClaimAssessmentState` (`TypedDict` with reducers) and testable nodes (`load_claim`, `check_policy`, `retrieve_evidence`, `calculate_estimate`, `prepare_assessment`, `route_assessment`), bounded by `max_steps`.
- **Routing:** Claim not found -> `END`; inactive policy -> `needs_review`; mandatory evidence missing -> `needs_information`; otherwise -> `ready_for_human_review`.
- **Specialists & Coordinator:** Policy Specialist (clauses/exclusions/citations), Evidence Specialist (required/missing SOP items), and Assessment Coordinator (combines findings without altering authoritative tool outputs).
- **Human-in-the-Loop & Memory Boundaries:** `create_review_request` + LangGraph `interrupt`/checkpointing (`thread_id`-scoped) supporting `approve`, `override` (requires reason), and `request_more_information`; preserves original AI recommendation and writes an append-only audit trail.

### 5. MCP Integration (`src/mcp/`)
- `FastMCP` server exposing `get_claim_details`, `lookup_policy_coverage`, and `search_knowledge` over existing Python services with input validation and role checks.
- Separate MCP client to list tool schemas and invoke tools, plus a LangGraph node adapter and a bounded research workflow (max 5 tool calls, cited summary, no web browsing).

### 6. Reliability, Streaming & ADK Benchmark (`src/observability/`, `src/services/`)
- Explicit timeouts on Gemini, embeddings, MCP, and DB calls; max 2 retries with bounded backoff on transient failures only (never retry validation, not-found, permission, or deterministic rule errors).
- Idempotency key on review-request creation; citation-only fallback if Gemini is unavailable.
- Safe progress events via LangGraph `stream_mode="updates"` (`claim_loaded`, `policy_checked`, `evidence_retrieved`, `estimate_calculated`, `specialists_completed`, `review_required`, `completed`, `failed`).
- Focused Google ADK proof of concept (`get_claim_details` + `search_knowledge`) for comparison with LangGraph.

### 7. Evaluation & Regression Suite (`tests/evaluation/`)
- 20 RAG golden questions (8 policy, 6 SOP, 4 historical, 2 unanswerable), 10 tool-call cases, 8 graph-routing cases, 3 human-review branch cases, and 5 reliability/failure cases.
- Separate scorecards for Retrieval (Recall@5, MRR, nDCG@5), Answers (citation validity, faithfulness, relevance, abstention accuracy), Tools, Workflow, and Reliability, plus end-to-end `CLM-1004` verification.

---

## Phase 2 — FastAPI Backend (`App-Backend/src/api/`)

Once Phase 1 is complete and verified, expose the validated services and LangGraph workflows through FastAPI:

- **Endpoints:**
  - `POST /documents/ingest` — trigger corpus ingestion/re-indexing and return ingestion report.
  - `POST /knowledge/query` — grounded RAG query with `question`, optional `source_types`, `top_k`, `session_id`, and role context.
  - `GET /claims/{claim_id}` — retrieve synthetic claim details.
  - `POST /claims/{claim_id}/preliminary-assessment` — run LangGraph preliminary assessment (with `StreamingResponse` support for live progress events).
  - `POST /claims/{claim_id}/submit-for-review` — create idempotent review request and pause at human-review interrupt.
  - `POST /reviews/{review_id}/decision` — submit `approve`, `override`, or `request_more_information` and resume workflow.
  - `GET /cases/{case_id}/audit` — retrieve append-only audit timeline and tool/agent trace.
  - `GET /health` — service health and ChromaDB/DB readiness check.
- **Cross-Cutting Concerns:**
  - Role and session context extraction from trusted application headers/context (never from prompt text).
  - Pydantic request/response validation, safe error responses, structured logging with correlation IDs, and API integration tests.

---

## Phase 3 — Streamlit Frontend UI

After the FastAPI backend is running and tested, build a Streamlit UI that consumes the FastAPI endpoints:

- **Claims Officer Workspace:**
  - Knowledge Base Q&A chat with role/session isolation, applied filter display, rewritten query visibility, and clickable source citations.
  - Claim Lookup & Preliminary Assessment view (`CLM-1004` demo) with live streaming progress events, deterministic coverage/estimate breakdown, and "Submit for Review" action.
- **Human Reviewer Workspace:**
  - Pending review queue showing the AI preliminary recommendation, policy/evidence specialist findings, citations, and missing information.
  - Decision form supporting `approve`, `override` (with mandatory reason), and `request_more_information`.
- **Audit & Evaluation Dashboard:**
  - Case audit timeline (`GET /cases/{case_id}/audit`) showing state transitions, reviewer decisions, and tool logs.
  - Evaluation scorecard summary (Retrieval, Answers, Tools, Workflow, Reliability).


---

## Notebook Findings & Winning Techniques Carried Into Production

The following validated findings from `App-Backend/notebooks/Day 32–40 Assignments/` directly determine the techniques used in the production `App-Backend/src/` modules:

| Day | Winning / Validated Technique | Production Decision for `App-Backend/src/` |
|---|---|---|
| **32** | **Recursive/semantic chunking** + **normalised metadata** | Preserves context better than fixed-size splitting; enforce metadata normalisation at ingestion time in persistent **ChromaDB** so every chunk traces to its exact source file and section. |
| **33** | **Hybrid Retrieval (Dense + BM25 + RRF) + Cross-Encoder Reranking** | Dense-only retrieval misses exact keywords/codes; use **Hybrid (Dense + BM25 + RRF `k=60`) + Cross-Encoder Reranking** as the default retrieval pipeline with explicit unanswerable-question abstention. |
| **34** | **Metadata filtering + History-aware query rewriting + Lightweight GraphRAG** | Prevent cross-source noise with fail-closed metadata filters, rewrite multi-turn follow-ups into standalone queries, and pair vector search with a lightweight entity-relationship graph. |
| **35** | **Pydantic-typed tools + Explicit graph control flow** | Typed schemas prevent malformed tool arguments; expose RAG search and deterministic business calculators as Pydantic-typed tools inside a bounded graph loop. |
| **36** | **LangGraph `TypedDict` state + Reducers + `max_steps` guard** | Standardize the agent core on LangGraph with `TypedDict` state, reducers, conditional routing, and explicit `max_steps` termination. |
| **37** | **Supervisor-to-specialist routing + HITL `interrupt`/resume + `thread_id` checkpoints** | Isolate domain logic in specialist nodes, use LangGraph `interrupt` + `Command(resume=...)` for human review, and scope checkpoints by `thread_id`. |
| **38** | **`FastMCP` tool server + Evidence-linked synthesis** | Decouple reusable domain tools via `FastMCP` and enforce citation-backed synthesis with explicit missing-evidence reporting. |
| **39** | **Bounded retries/timeouts/idempotency + `stream_mode="updates"`** | Guard all external/tool calls with max 2 retries, timeouts, fallbacks, and idempotency keys; stream progress via LangGraph `stream_mode="updates"` + FastAPI `StreamingResponse`. |
| **40** | **Automated regression suite + Production-readiness checklist** | Gate every incremental release with automated regression evals (normal, edge, unanswerable, failure/escalation) and end-to-end `CLM-1004` verification. |


---

## Incremental Project Scope & Guardrails (In-Scope vs. Deferred)

### In-Scope Components
| Component | Incremental Project Scope |
|---|---|
| **PDF ingestion and chunking** | Implement |
| **Gemini embeddings and Chroma** | Implement |
| **Hybrid retrieval (Dense + BM25 + RRF)** | Implement |
| **RAG evaluation** | Implement basic metrics |
| **Metadata filtering** | Implement |
| **Conversation memory** | Implement basic session memory via LangGraph checkpointer (`MemorySaver` / `SqliteSaver` keyed by `thread_id`) |
| **Python tools** | Implement 3–4 tools |
| **Gemini function calling** | Implement one example |
| **LangGraph** | Implement one workflow |
| **Multi-agent system** | Demonstrate a simple specialist/coordinator pattern |
| **Human-in-the-loop** | Implement one review checkpoint |
| **FastAPI** | Implement |
| **Testing and logging** | Implement baseline |

### Deferred / Out-of-Scope Advanced Topics
The following topics are **not** required in the Incremental Project:
- Query rewriting
- Query re-ranking
- Memory persistence
- MCP
- Redis caching
- Knowledge graph

> **Note:** Do not focus on these topics for the Incremental Project. If asked by SMEs, state that these are advanced topics covered theoretically and can be added later if needed.
