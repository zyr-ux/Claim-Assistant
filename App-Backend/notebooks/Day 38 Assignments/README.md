# Day 38 — Advanced Agent Patterns, Tool Integration and Research Agent

**Directory:** [Day 38 Assignments](./)

## Assignments Showcase
- **38.1 — Advanced routing and delegation** ([Assignment_38.1.ipynb](./Assignment_38.1.ipynb)): Decomposes complex multi-source questions into sub-tasks and delegates them to specialized workers.
- **38.2 — Reusable tools through MCP/FastMCP** ([Assignment_38.2.ipynb](./Assignment_38.2.ipynb)): Exposes validated domain tools through a `FastMCP` server and invokes them from an MCP client.
- **38.3 — Bounded research workflow** ([Assignment_38.3.ipynb](./Assignment_38.3.ipynb)): Collects evidence across sources and synthesizes findings with explicit citations and missing-evidence handling.

## Conclusion & Takeaway for the Incremental Project
- **What we validated:** `FastMCP` decouples reusable tools from agent orchestration, and structured evidence synthesis prevents unsupported claims when evidence is missing.
- **Project Takeaway:** Expose reusable domain tools via **FastMCP** and enforce **evidence-linked synthesis** with explicit missing-evidence reporting.
