# Day 32 — RAG Foundations, Embeddings and Ingestion

**Directory:** [Day 32 Assignments](./)

## Assignments Showcase
- **32.1 — Inspect and normalise enterprise documents** ([Assignment_32.1.ipynb](./Assignment_32.1.ipynb)): Loads raw enterprise text, inspects structure, and normalises metadata fields (source, section, timestamps) into a consistent schema.
- **32.2 — Compare chunking strategies** ([Assignment_32.2.ipynb](./Assignment_32.2.ipynb)): Compares fixed-size vs. recursive/semantic chunking on boundary preservation, chunk count, and retrieval coherence.
- **32.3 — Create and persist a vector collection** ([Assignment_32.3.ipynb](./Assignment_32.3.ipynb)): Embeds chunks using Gemini embeddings, persists them to a local vector store (Chroma/FAISS), and verifies reload + provenance retrieval.

## Conclusion & Takeaway for the Incremental Project
- **What we validated:** Recursive/semantic chunking preserves context better than fixed-size splitting, and normalising metadata at ingestion time is essential for source provenance.
- **Project Takeaway:** Build the ingestion pipeline with **normalised metadata**, **recursive/semantic chunking**, and **persistent Chroma/FAISS storage** so every retrieved chunk can be traced back to its exact source file and section.
