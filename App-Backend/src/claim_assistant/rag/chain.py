from pathlib import Path
from typing import Any

from claim_assistant.agents.chat_agent.chat_graph import run_chat_graph
from claim_assistant.config.settings import CHROMA_COLLECTION_NAME


def answer_knowledge_query(
    question: str,
    role: str = "claims_officer",
    top_k: int = 5,
    source_types: list[str] | None = None,
    session_id: str | None = None,
    collection_name: str = CHROMA_COLLECTION_NAME,
    persist_dir: Path | None = None,
    db_path: Path | None = None,
    embeddings_client: Any = None,
    llm_client: Any = None,
    corpus_chunks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    del db_path
    return run_chat_graph(
        question=question,
        role=role,
        top_k=top_k,
        source_types=source_types,
        session_id=session_id,
        collection_name=collection_name,
        persist_dir=persist_dir,
        embeddings_client=embeddings_client,
        llm_client=llm_client,
        corpus_chunks=corpus_chunks,
    )
