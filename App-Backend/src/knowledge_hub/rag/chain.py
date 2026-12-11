from pathlib import Path
from typing import Any

from knowledge_hub.config.settings import CHROMA_COLLECTION_NAME
from knowledge_hub.memory.session_store import append_message, get_session_history
from knowledge_hub.rag.answer_generator import generate_grounded_answer
from knowledge_hub.retrieval.retriever import hybrid_retrieve


def _format_history(messages: list[dict[str, str]]) -> str:
    lines: list[str] = []
    for msg in messages:
        lines.append(f"{msg['role']}: {msg['content']}")
    return "\n".join(lines)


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
    history_text = ""
    if session_id:
        past_messages = get_session_history(session_id=session_id, db_path=db_path)
        history_text = _format_history(past_messages)

    chunks = hybrid_retrieve(
        query=question,
        role=role,
        top_k=top_k,
        source_types=source_types,
        collection_name=collection_name,
        persist_dir=persist_dir,
        embeddings_client=embeddings_client,
        corpus_chunks=corpus_chunks,
    )

    answer_text, citations = generate_grounded_answer(
        question=question,
        chunks=chunks,
        history_text=history_text,
        llm_client=llm_client,
    )

    if session_id:
        append_message(session_id=session_id, role="user", content=question, db_path=db_path)
        append_message(session_id=session_id, role="assistant", content=answer_text, db_path=db_path)

    citation_dicts: list[dict[str, Any]] = []
    for citation in citations:
        citation_dicts.append(citation.model_dump())

    return {
        "question": question,
        "answer": answer_text,
        "citations": citation_dicts,
        "retrieved_count": len(chunks),
    }
