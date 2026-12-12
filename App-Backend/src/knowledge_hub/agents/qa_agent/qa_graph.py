import operator
from pathlib import Path
from typing import Annotated, Any, cast

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from knowledge_hub.config.settings import CHROMA_COLLECTION_NAME
from knowledge_hub.rag.answer_generator import generate_grounded_answer
from knowledge_hub.retrieval.retriever import hybrid_retrieve

_DEFAULT_QA_CHECKPOINTER = MemorySaver()


class QAState(TypedDict):
    question: str
    role: str
    top_k: int
    source_types: list[str] | None
    session_id: str | None
    collection_name: str
    persist_dir: Path | None
    embeddings_client: Any
    llm_client: Any
    corpus_chunks: list[dict[str, Any]] | None
    messages: Annotated[list[dict[str, str]], operator.add]
    history_text: str
    chunks: list[dict[str, Any]]
    answer: str
    citations: list[dict[str, Any]]
    retrieved_count: int


def _format_history(messages: list[dict[str, str]]) -> str:
    lines: list[str] = []
    for msg in messages:
        lines.append(f"{msg['role']}: {msg['content']}")
    return "\n".join(lines)


def load_history_node(state: QAState) -> dict[str, Any]:
    if not state.get("session_id"):
        return {"history_text": ""}
    past_messages = state.get("messages", [])
    return {"history_text": _format_history(past_messages)}


def retrieve_node(state: QAState) -> dict[str, Any]:
    chunks = hybrid_retrieve(
        query=state["question"],
        role=state.get("role", "claims_officer"),
        top_k=state.get("top_k", 5),
        source_types=state.get("source_types"),
        collection_name=state.get("collection_name", CHROMA_COLLECTION_NAME),
        persist_dir=state.get("persist_dir"),
        embeddings_client=state.get("embeddings_client"),
        corpus_chunks=state.get("corpus_chunks"),
    )
    return {"chunks": chunks, "retrieved_count": len(chunks)}


def generate_node(state: QAState) -> dict[str, Any]:
    answer_text, citations = generate_grounded_answer(
        question=state["question"],
        chunks=state.get("chunks", []),
        history_text=state.get("history_text", ""),
        llm_client=state.get("llm_client"),
    )
    new_messages: list[dict[str, str]] = []
    if state.get("session_id"):
        new_messages = [
            {"role": "user", "content": state["question"]},
            {"role": "assistant", "content": answer_text},
        ]

    citation_dicts: list[dict[str, Any]] = []
    for citation in citations:
        citation_dicts.append(citation.model_dump())

    return {
        "answer": answer_text,
        "citations": citation_dicts,
        "messages": new_messages,
    }


def build_qa_graph(checkpointer: Any = None):
    graph = StateGraph(cast(Any, QAState))
    graph.add_node("load_history", load_history_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)

    graph.add_edge(START, "load_history")
    graph.add_edge("load_history", "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    return graph.compile(checkpointer=checkpointer or _DEFAULT_QA_CHECKPOINTER)


def run_qa_graph(
    question: str,
    role: str = "claims_officer",
    top_k: int = 5,
    source_types: list[str] | None = None,
    session_id: str | None = None,
    collection_name: str = CHROMA_COLLECTION_NAME,
    persist_dir: Path | None = None,
    embeddings_client: Any = None,
    llm_client: Any = None,
    corpus_chunks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    compiled = build_qa_graph()
    thread_id = session_id or "default"
    result = compiled.invoke(
        {
            "question": question,
            "role": role,
            "top_k": top_k,
            "source_types": source_types,
            "session_id": session_id,
            "collection_name": collection_name,
            "persist_dir": persist_dir,
            "embeddings_client": embeddings_client,
            "llm_client": llm_client,
            "corpus_chunks": corpus_chunks,
            "history_text": "",
            "chunks": [],
            "answer": "",
            "citations": [],
            "retrieved_count": 0,
        },
        config={"configurable": {"thread_id": thread_id}},
    )
    return {
        "question": question,
        "answer": result.get("answer", ""),
        "citations": result.get("citations", []),
        "retrieved_count": result.get("retrieved_count", 0),
    }
