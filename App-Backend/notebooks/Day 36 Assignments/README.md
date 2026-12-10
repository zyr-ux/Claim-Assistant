# Day 36 — LangGraph Architecture, Stateful Agents and Planning

**Directory:** [Day 36 Assignments](./)

## Assignments Showcase
- **36.1 — Typed state and reducers** ([Assignment_36.1.ipynb](./Assignment_36.1.ipynb)): Defines `TypedDict` graph state with message/list reducers so state updates accumulate cleanly across nodes.
- **36.2 — Agent loop with tool execution and routing** ([Assignment_36.2.ipynb](./Assignment_36.2.ipynb)): Implements conditional routing between agent and tool nodes for single-tool, multi-step, and no-tool queries.
- **36.3 — Bounded planning and execution** ([Assignment_36.3.ipynb](./Assignment_36.3.ipynb)): Enforces `max_steps` and explicit error/termination paths so the agent never enters an infinite loop.

## Conclusion & Takeaway for the Incremental Project
- **What we validated:** `TypedDict` state with reducers and explicit `max_steps` guards make multi-step agent loops deterministic, debuggable, and safe.
- **Project Takeaway:** Standardize the agent core on **LangGraph** with **typed state, conditional routing, and bounded step limits**.
