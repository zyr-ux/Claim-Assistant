# Day 33 — RAG Pipeline, Retrieval Optimisation and Evaluation

**Directory:** [Day 33 Assignments](./)

## Assignments Showcase
- **33.1 — Build the baseline RAG chain** ([Assignment_33.1.ipynb](./Assignment_33.1.ipynb)): Implements a basic dense-vector retrieval + Gemini generation chain as a measurable baseline.
- **33.2 — Add hybrid retrieval and RRF** ([Assignment_33.2.ipynb](./Assignment_33.2.ipynb)): Combines dense vector search with BM25 keyword search using Reciprocal Rank Fusion (RRF) to handle both paraphrased and exact-term queries.
- **33.3 — Rerank and evaluate** ([Assignment_33.3.ipynb](./Assignment_33.3.ipynb)): Adds cross-encoder reranking on top of hybrid candidates and evaluates baseline vs. improved pipelines on exact-term, paraphrased, and unanswerable questions.

## Conclusion & Takeaway for the Incremental Project
- **What we validated:** Dense-only retrieval misses exact keywords/codes, while Hybrid (Dense + BM25 + RRF) plus cross-encoder reranking consistently improves top-k precision and groundedness.
- **Project Takeaway:** Use **Hybrid Retrieval (Dense + BM25 + RRF) with cross-encoder reranking** as the default retrieval pipeline, paired with explicit unanswerable-question handling.
