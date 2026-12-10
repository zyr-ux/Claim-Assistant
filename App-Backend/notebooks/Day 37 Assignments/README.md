# Day 37 — Multi-Agent Systems, Human Approval, Memory and State

**Directory:** [Day 37 Assignments](./)

## Assignments Showcase
- **37.1 — Specialist workers and supervisor/router** ([Assignment_37.1.ipynb](./Assignment_37.1.ipynb)): Routes incoming requests from a supervisor node to domain-specific specialist workers.
- **37.2 — Human approval with interrupt/resume** ([Assignment_37.2.ipynb](./Assignment_37.2.ipynb)): Pauses execution before sensitive actions using LangGraph `interrupt` and resumes with `Command(resume=...)` after human review.
- **37.3 — Graph state, session history and long-term memory** ([Assignment_37.3.ipynb](./Assignment_37.3.ipynb)): Persists graph checkpoints across isolated `thread_id` sessions and maintains audit details.

## Conclusion & Takeaway for the Incremental Project
- **What we validated:** Supervisor-to-specialist routing isolates domain logic, while LangGraph `interrupt` + checkpointing enables clean human-in-the-loop (HITL) approval and session isolation.
- **Project Takeaway:** Implement **supervisor-specialist routing**, **HITL `interrupt`/resume** for claims/disputes, and **`thread_id`-scoped checkpoint persistence**.
