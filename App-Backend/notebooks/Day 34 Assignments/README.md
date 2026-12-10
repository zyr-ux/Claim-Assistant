# Day 34 — Multi-Document RAG, Metadata, Conversational Retrieval and Graphs

**Directory:** [Day 34 Assignments](./)

## Assignments Showcase
- **34.1 — Multi-source retrieval and metadata filtering** ([Assignment_34.1.ipynb](./Assignment_34.1.ipynb)): Filters retrieval across multiple document sources using metadata constraints (department, document type, date).
- **34.2 — Conversational RAG and query contextualization** ([Assignment_34.2.ipynb](./Assignment_34.2.ipynb)): Rewrites follow-up questions using conversation history into standalone queries before retrieval.
- **34.3 — Knowledge graph and GraphRAG proof of concept** ([Assignment_34.3.ipynb](./Assignment_34.3.ipynb)): Builds a lightweight entity-relationship graph to answer multi-hop/relationship queries alongside vector search.

## Conclusion & Takeaway for the Incremental Project
- **What we validated:** Metadata filtering prevents cross-source noise, history-aware query rewriting is required for multi-turn follow-ups, and a small graph complements vector search for relationship questions.
- **Project Takeaway:** Support **metadata-constrained retrieval**, **history-aware query contextualization**, and **lightweight graph relationship lookups** in the Enterprise RAG service.
