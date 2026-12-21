# Claim Assistant Assignments Index (Days 32–40)

This index links to each day's assignment overview document and directory, and summarizes the **winning approach** to carry forward into the **Claim Assistant Incremental Project**.

## Daily Assignments Index

| Day | Topic | Overview |
| :--- | :--- | :--- |
| **Day 32** | RAG Foundations, Embeddings & Ingestion | Load/normalise docs, compare chunking, and persist Gemini embeddings in Chroma/FAISS ([Details](./Day%2032%20Assignments/README.md)) |
| **Day 33** | RAG Pipeline, Retrieval Optimisation & Evaluation | Upgrade baseline RAG to Hybrid Retrieval (Dense + BM25 + RRF) with cross-encoder reranking ([Details](./Day%2033%20Assignments/README.md)) |
| **Day 34** | Multi-Document RAG, Metadata, Conversational & Graphs | Add metadata filtering, history-aware query rewriting, and lightweight GraphRAG ([Details](./Day%2034%20Assignments/README.md)) |
| **Day 35** | Agentic AI, Tool Calling & LangGraph Intro | Contrast chains vs. agents, define Pydantic-typed tools, and model control flow as a graph ([Details](./Day%2035%20Assignments/README.md)) |
| **Day 36** | LangGraph Architecture, Stateful Agents & Planning | Use `TypedDict` state, reducers, conditional routing, and bounded step limits ([Details](./Day%2036%20Assignments/README.md)) |
| **Day 37** | Multi-Agent Systems, Human Approval, Memory & State | Route supervisor-to-specialists with HITL `interrupt`/resume and `thread_id` checkpoints ([Details](./Day%2037%20Assignments/README.md)) |
| **Day 38** | Advanced Agent Patterns, MCP & Research Agent | Decompose research tasks, expose reusable tools via FastMCP, and synthesize evidence ([Details](./Day%2038%20Assignments/README.md)) |
| **Day 39** | Agent Reliability, Streaming & Customer Support | Add retries/timeouts/idempotency, FastAPI streaming, and compare LangGraph vs. ADK ([Details](./Day%2039%20Assignments/README.md)) |
| **Day 40** | Agent Evaluation, Production Design & Case Study | Run automated regression evals, production-readiness checks, and end-to-end claims workflow ([Details](./Day%2040%20Assignments/README.md)) |

---

## Conclusion & Winning Approach for the Incremental Project

To build the **Claim Assistant** incremental project cleanly and reliably, the winning architecture combines the strongest patterns validated in the notebooks:

1. **Retrieval & Ingestion (Days 32–34):**
   - Use **recursive/semantic chunking** with **normalized metadata** and persistent **Chroma/FAISS** storage.
   - Use **Hybrid Retrieval (Dense + BM25) with RRF** and **cross-encoder reranking** as the default retrieval pipeline, paired with **metadata filtering** and **history-aware query rewriting** for follow-ups.
2. **Agent Orchestration & State (Days 35–37):**
   - Standardize on **LangGraph** with `TypedDict` state, **Pydantic-typed tools**, and **bounded step limits** (`max_steps`) for deterministic termination.
   - Use **supervisor-to-specialist routing** with **LangGraph `interrupt`/checkpointing** for human-in-the-loop approval and isolated `thread_id` sessions.
3. **Tooling, Reliability & Streaming (Days 38–39):**
   - Expose reusable domain tools via **FastMCP** where externalized, and guard all tool/LLM calls with **retries, timeouts, fallbacks, and idempotency**.
   - Stream progress events via LangGraph `stream_mode="updates"` and FastAPI `StreamingResponse`.
4. **Evaluation & Production Readiness (Day 40):**
   - Gate every incremental change with an **automated evaluation & regression suite** (covering normal, edge, unanswerable, and failure/escalation cases) and maintain clear architecture/runbook documentation.
