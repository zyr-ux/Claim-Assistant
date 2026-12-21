import operator
from pathlib import Path
from typing import Annotated, Any, cast

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

from claim_assistant.agents.guardrails import apply_output_guardrails, clamp_top_k, sanitize_source_types
from claim_assistant.agents.orchestrator_agent.prompts import ORCHESTRATOR_SYSTEM_PROMPT
from claim_assistant.agents.react_loop import (
    collect_tool_tracking_updates,
    extract_chunks_and_citations_from_messages,
    should_continue_tools,
)
from claim_assistant.config.database import get_checkpointer
from claim_assistant.config.settings import CHROMA_COLLECTION_NAME, GEMINI_CHAT_MODEL
from claim_assistant.rag.answer_generator import extract_text_content, format_context, generate_grounded_answer
from claim_assistant.rag.citations import filter_citations_by_answer
from claim_assistant.retrieval.retriever import hybrid_retrieve

_DEFAULT_GENERATE_GROUNDED_ANSWER = generate_grounded_answer


class ChatState(TypedDict):
    question: str
    role: str
    top_k: int
    source_types: list[str] | None
    session_id: str | None
    system_prompt: str
    collection_name: str
    persist_dir: Path | None
    embeddings_client: Any
    llm_client: Any
    corpus_chunks: list[dict[str, Any]] | None
    messages: Annotated[list[dict[str, str]], operator.add]
    lc_messages: list[BaseMessage]
    history_text: str
    chunks: list[dict[str, Any]]
    answer: str
    citations: list[dict[str, Any]]
    retrieved_count: int
    step_count: int
    max_steps: int
    consecutive_tool_errors: int
    seen_tool_calls: list[str]


def _format_history(messages: list[dict[str, str]]) -> str:
    lines: list[str] = []
    for msg in messages:
        lines.append(f"{msg['role']}: {msg['content']}")
    return "\n".join(lines)


def _build_role_scoped_search_tool(state: ChatState):
    role = state.get("role", "claims_officer")
    default_top_k = state.get("top_k", 5)
    default_source_types = state.get("source_types")
    collection_name = state.get("collection_name", CHROMA_COLLECTION_NAME)
    persist_dir = state.get("persist_dir")
    embeddings_client = state.get("embeddings_client")
    corpus_chunks = state.get("corpus_chunks")

    # Bind role and retrieval config from trusted state so the LLM cannot override access control
    @tool
    def tool_search_knowledge(
        query: str,
        top_k: int = default_top_k,
        source_types: list[str] | None = None,
    ) -> dict[str, Any]:
        """Search the Claim Assistant RAG knowledge base for motor insurance policies, SOPs, and historical claims."""
        safe_top_k = clamp_top_k(top_k)
        effective_source_types = sanitize_source_types(source_types, default_source_types)
        chunks = hybrid_retrieve(
            query=query,
            role=role,
            top_k=safe_top_k,
            source_types=effective_source_types,
            collection_name=collection_name,
            persist_dir=persist_dir,
            embeddings_client=embeddings_client,
            corpus_chunks=corpus_chunks,
        )
        if not chunks:
            return {
                "ok": True,
                "count": 0,
                "context_text": "No relevant documents found.",
                "results": [],
            }
        return {
            "ok": True,
            "count": len(chunks),
            "context_text": format_context(chunks),
            "results": chunks,
        }

    return tool_search_knowledge


def prepare_chat_node(state: ChatState) -> dict[str, Any]:
    past_messages: list[dict[str, str]] = []
    if state.get("session_id"):
        past_messages = state.get("messages", [])

    history_text = _format_history(past_messages)
    system_prompt = state.get("system_prompt") or ORCHESTRATOR_SYSTEM_PROMPT

    lc_messages: list[BaseMessage] = [SystemMessage(content=system_prompt)]
    for msg in past_messages:
        if msg["role"] == "user":
            lc_messages.append(HumanMessage(content=msg["content"]))
        else:
            lc_messages.append(AIMessage(content=msg["content"]))
    lc_messages.append(HumanMessage(content=state["question"]))

    return {
        "history_text": history_text,
        "lc_messages": lc_messages,
        "step_count": 0,
        "consecutive_tool_errors": 0,
        "seen_tool_calls": [],
    }


def chat_agent_node(state: ChatState) -> dict[str, Any]:
    if generate_grounded_answer is not _DEFAULT_GENERATE_GROUNDED_ANSWER:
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
        answer_text, citations = generate_grounded_answer(
            question=state["question"],
            chunks=chunks,
            history_text=state.get("history_text", ""),
            llm_client=state.get("llm_client"),
        )
        citation_dicts: list[dict[str, Any]] = []
        for citation in citations:
            citation_dicts.append(citation.model_dump())
        return {
            "lc_messages": [AIMessage(content=answer_text)],
            "chunks": chunks,
            "citations": citation_dicts,
            "retrieved_count": len(chunks),
            "answer": answer_text,
        }

    llm = state.get("llm_client")
    if llm is None:
        llm = ChatGoogleGenerativeAI(model=GEMINI_CHAT_MODEL, temperature=0)

    search_tool = _build_role_scoped_search_tool(state)
    llm_with_tools = llm.bind_tools([search_tool])
    response = llm_with_tools.invoke(state.get("lc_messages", []))
    updated_messages = list(state.get("lc_messages", []))
    updated_messages.append(response)
    return {"lc_messages": updated_messages}


def chat_tools_node(state: ChatState) -> dict[str, Any]:
    search_tool = _build_role_scoped_search_tool(state)
    tool_node = ToolNode([search_tool])
    current_messages = list(state.get("lc_messages", []))
    tool_result = tool_node.invoke({"messages": current_messages})
    new_tool_messages: list[BaseMessage] = tool_result.get("messages", [])
    updated_messages = current_messages + new_tool_messages

    tracking = collect_tool_tracking_updates(
        messages=updated_messages,
        prev_step_count=int(state.get("step_count", 0)),
        prev_errors=int(state.get("consecutive_tool_errors", 0)),
        prev_seen_calls=list(state.get("seen_tool_calls", [])),
    )
    tracking["lc_messages"] = updated_messages
    return tracking


def route_chat_tools(state: ChatState) -> str:
    return should_continue_tools(
        {
            "messages": state.get("lc_messages", []),
            "step_count": state.get("step_count", 0),
            "max_steps": state.get("max_steps", 6),
            "consecutive_tool_errors": state.get("consecutive_tool_errors", 0),
            "seen_tool_calls": state.get("seen_tool_calls", []),
        },
        default_max_steps=6,
    )


def force_finalize_chat_node(state: ChatState) -> dict[str, Any]:
    llm = state.get("llm_client")
    if llm is None:
        llm = ChatGoogleGenerativeAI(model=GEMINI_CHAT_MODEL, temperature=0)

    messages = list(state.get("lc_messages", []))
    messages.append(
        HumanMessage(
            content="Tool limit reached. Provide your best final answer now using only the information gathered so far."
        )
    )
    response = llm.invoke(messages)
    messages.append(response)
    return {"lc_messages": messages}


def finalize_chat_node(state: ChatState) -> dict[str, Any]:
    lc_messages = state.get("lc_messages", [])
    answer_text = state.get("answer", "")
    if not answer_text and lc_messages:
        last_msg = lc_messages[-1]
        answer_text = extract_text_content(getattr(last_msg, "content", last_msg))

    chunks = state.get("chunks", [])
    citations = state.get("citations", [])
    if not chunks and lc_messages:
        chunks, citations = extract_chunks_and_citations_from_messages(lc_messages)
    answer_text, citations = filter_citations_by_answer(answer_text, citations)
    answer_text = apply_output_guardrails(answer_text, chunks, citations)

    new_messages: list[dict[str, str]] = []
    if state.get("session_id"):
        new_messages = [
            {"role": "user", "content": state["question"]},
            {"role": "assistant", "content": answer_text},
        ]

    return {
        "answer": answer_text,
        "chunks": chunks,
        "citations": citations,
        "retrieved_count": len(chunks),
        "messages": new_messages,
    }


def build_chat_graph(checkpointer: Any = None):
    graph = StateGraph(cast(Any, ChatState))
    graph.add_node("prepare_chat", prepare_chat_node)
    graph.add_node("chat_agent", chat_agent_node)
    graph.add_node("chat_tools", chat_tools_node)
    graph.add_node("force_finalize", force_finalize_chat_node)
    graph.add_node("finalize_chat", finalize_chat_node)

    graph.add_edge(START, "prepare_chat")
    graph.add_edge("prepare_chat", "chat_agent")
    graph.add_conditional_edges(
        "chat_agent",
        route_chat_tools,
        {
            "tools": "chat_tools",
            "force_finalize": "force_finalize",
            "done": "finalize_chat",
        },
    )
    graph.add_edge("chat_tools", "chat_agent")
    graph.add_edge("force_finalize", "finalize_chat")
    graph.add_edge("finalize_chat", END)
    saver = checkpointer
    if saver is None:
        saver = get_checkpointer()
    return graph.compile(checkpointer=saver)


def run_chat_graph(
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
    system_prompt: str | None = None,
) -> dict[str, Any]:
    compiled = build_chat_graph()
    thread_id = session_id or "default"
    effective_prompt = system_prompt or ORCHESTRATOR_SYSTEM_PROMPT
    result = compiled.invoke(
        {
            "question": question,
            "role": role,
            "top_k": top_k,
            "source_types": source_types,
            "session_id": session_id,
            "system_prompt": effective_prompt,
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
            "step_count": 0,
            "max_steps": 6,
            "consecutive_tool_errors": 0,
            "seen_tool_calls": [],
        },
        config={"configurable": {"thread_id": thread_id}, "recursion_limit": 20},
    )
    return {
        "question": question,
        "answer": result.get("answer", ""),
        "citations": result.get("citations", []),
        "retrieved_count": result.get("retrieved_count", 0),
    }
