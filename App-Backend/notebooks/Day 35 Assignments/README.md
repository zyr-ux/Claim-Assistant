# Day 35 — Agentic AI, Tool Calling and LangGraph Introduction

**Directory:** [Day 35 Assignments](./)

## Assignments Showcase
- **35.1 — Compare chain, workflow and agent behaviour** ([Assignment_35.1.ipynb](./Assignment_35.1.ipynb)): Contrasts fixed chains/workflows against dynamic tool-calling agents on routing flexibility and predictability.
- **35.2 — Define typed business tools** ([Assignment_35.2.ipynb](./Assignment_35.2.ipynb)): Defines Pydantic-typed tools (RAG search + deterministic calculator/lookup) and executes Gemini tool calls in application code.
- **35.3 — Model a workflow as a graph** ([Assignment_35.3.ipynb](./Assignment_35.3.ipynb)): Models multi-step control flow as an explicit state graph with clear nodes and edges.

## Conclusion & Takeaway for the Incremental Project
- **What we validated:** Typed tool schemas prevent malformed tool arguments, and explicit graph control flow keeps agent behaviour predictable and traceable.
- **Project Takeaway:** Expose RAG search and deterministic business calculators as **Pydantic-typed tools** inside an **explicit graph workflow** with bounded tool-call loops.
