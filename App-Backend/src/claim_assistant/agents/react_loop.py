import ast
import json
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from claim_assistant.rag.answer_generator import format_context
from claim_assistant.rag.citations import extract_citations


def extract_tool_call_signature(tool_call: Mapping[str, Any]) -> str:
    name = str(tool_call.get("name", ""))
    args = tool_call.get("args", {})
    try:
        serialized_args = json.dumps(args, sort_keys=True, default=str)
    except Exception:
        serialized_args = str(args)
    return f"{name}:{serialized_args}"


def should_continue_tools(state: dict[str, Any], default_max_steps: int = 8) -> str:
    messages: list[BaseMessage] = state.get("messages", [])
    if not messages:
        return "done"

    last_message = messages[-1]
    if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
        return "done"

    step_count = int(state.get("step_count", 0))
    max_steps = int(state.get("max_steps", default_max_steps))
    if step_count >= max_steps:
        return "force_finalize"

    consecutive_errors = int(state.get("consecutive_tool_errors", 0))
    if consecutive_errors >= 2:
        return "force_finalize"

    seen_calls: list[str] = list(state.get("seen_tool_calls", []))
    for call in last_message.tool_calls:
        sig = extract_tool_call_signature(call)
        if sig in seen_calls:
            return "force_finalize"

    return "tools"


def collect_tool_tracking_updates(
    messages: list[BaseMessage],
    prev_step_count: int,
    prev_errors: int,
    prev_seen_calls: list[str],
) -> dict[str, Any]:
    seen = list(prev_seen_calls)
    consecutive_errors = prev_errors

    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for call in msg.tool_calls:
                sig = extract_tool_call_signature(call)
                if sig not in seen:
                    seen.append(sig)
            break

    if messages and isinstance(messages[-1], ToolMessage):
        payload = parse_tool_message_content(messages[-1].content)
        if isinstance(payload, dict) and payload.get("ok") is False:
            consecutive_errors += 1
        else:
            consecutive_errors = 0

    return {
        "step_count": prev_step_count + 1,
        "consecutive_tool_errors": consecutive_errors,
        "seen_tool_calls": seen,
    }


def parse_tool_message_content(content: Any) -> Any:
    if isinstance(content, (dict, list)):
        return content
    if isinstance(content, str):
        stripped = content.strip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                return json.loads(stripped)
            except Exception:
                try:
                    return ast.literal_eval(stripped)
                except Exception:
                    return content
    return content


def _numbered_search_results(
    messages: Sequence[BaseMessage], start_index: int
) -> Iterator[tuple[int, dict[str, Any], dict[int, dict[str, Any]]]]:
    chunk_indices: dict[str, int] = {}
    chunks_by_index: dict[int, dict[str, Any]] = {}
    next_index = start_index
    for position, msg in enumerate(messages):
        if not isinstance(msg, ToolMessage) or msg.name != "tool_search_knowledge":
            continue
        payload = parse_tool_message_content(msg.content)
        if not isinstance(payload, dict):
            continue
        results = payload.get("results", [])
        if not isinstance(results, list):
            continue
        numbered: dict[int, dict[str, Any]] = {}
        for chunk in results:
            if not isinstance(chunk, dict):
                continue
            chunk_id = str(chunk.get("chunk_id", ""))
            index = chunk_indices.get(chunk_id)
            if index is None:
                index = next_index
                next_index += 1
                chunks_by_index[index] = chunk
                if chunk_id:
                    chunk_indices[chunk_id] = index
            numbered.setdefault(index, chunks_by_index[index])
        yield position, payload, numbered


def number_search_messages(messages: list[BaseMessage], new_messages_start: int) -> list[BaseMessage]:
    for position, payload, numbered in _numbered_search_results(messages, 1):
        if position < new_messages_start or not numbered:
            continue
        context_parts: list[str] = []
        for index, chunk in numbered.items():
            context_parts.append(format_context([chunk], index))
        context = "\n\n---\n\n".join(context_parts)
        payload = {**payload, "context_text": context, "results": list(numbered.values()), "count": len(numbered)}
        messages[position] = messages[position].model_copy(
            update={"content": json.dumps(payload)}
        )
    return messages


def extract_chunks_and_citations_from_messages(
    messages: Sequence[BaseMessage],
    start_index: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    chunks_by_index: dict[int, dict[str, Any]] = {}
    for _, _, numbered in _numbered_search_results(messages, start_index):
        for index, chunk in numbered.items():
            chunks_by_index.setdefault(index, chunk)
    all_chunks = list(chunks_by_index.values())
    citation_models = extract_citations(all_chunks, start_index=start_index)
    citations: list[dict[str, Any]] = []
    for citation in citation_models:
        citations.append(citation.model_dump())
    return all_chunks, citations
