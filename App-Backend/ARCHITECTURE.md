# KnowledgeHub — System Architecture

## 1. System Overview

KnowledgeHub is an internal motor insurance claims resolution assistant for **Northstar Assurance**. It combines grounded RAG over policies and SOPs, deterministic business tools, and a human-in-the-loop LangGraph workflow. It operates strictly as decision support and never autonomously approves, rejects, or settles a claim.

---

## 2. Data & Storage Architecture

### Repository Data Layout (`App-Backend/data/`)
| Folder | Purpose | Contents |
|---|---|---|
| `data/raw/` | Unstructured RAG corpus | `policies/` (6 PDFs/TXTs), `sops/` (5 PDFs/TXTs), `historical_claims/` (8 PDFs/TXTs) |
| `data/metadata/` | Corpus provenance | `dataset_manifest.json`, `document_metadata.json` |
| `data/seed_data/` | Pre-seeded structured records | `claims.json`, `policies.json`, `coverage_rules.json`, `rate_card.json` |
| `data/evaluation/` | Benchmarks & test scenarios | `rag_golden_questions.json`, `tool_test_cases.json`, `claim_workflow_scenarios.json` |

### Persistence Layer (`App-Backend/storage/`)
- **ChromaDB (`knowledgehub_claims`):** Stores chunk vectors (Gemini embeddings), text, and required metadata (`document_id`, `source_type`, `title`, `effective_date`, `version`, `department`, `access_level`, `page`/`section`).
- **SQLite (`storage/knowledgehub.db`):**
  - Seeded from `data/seed_data/` on startup (`claims`, `policies`, `coverage_rules`, `rate_card`).
  - Stores new claims, `review_requests`, `review_decisions`, append-only `audit_logs`, and `session_messages` (keyed by `session_id`).

---

## 3. Component Boundaries

| Component | Owns | Does Not Own |
|---|---|---|
| **ChromaDB + BM25** | Hybrid retrieval (Dense + BM25 + RRF `k=60`) and metadata filtering | Coverage decisions or answer generation |
| **Gemini** | Grounded drafting, citations, abstention, and proposing tool calls | Authoritative claim facts or business-rule outcomes |
| **Python Tools (`src/tools/`)** | Deterministic lookups (`get_claim_details`, `lookup_policy_coverage`, `calculate_repair_estimate`) | Free-form LLM reasoning |
| **LangGraph (`src/workflows/`)** | `ClaimAssessmentState`, routing, `max_steps` guard, and HITL `interrupt`/resume | Hidden business rules in prompts |
| **SQLite (`storage/knowledgehub.db`)** | Claims, policies, session memory, review state, and audit trail | Vector similarity search |
| **Human Reviewer** | Authorised `approve`, `override` (with reason), or `request_more_information` | Silent overwrite of AI recommendation |
