import ast
import json
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from claim_assistant.rag.citations import extract_citations


def extract_tool_call_signature(tool_call: dict[str, Any]) -> str:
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


def extract_chunks_and_citations_from_messages(
    messages: list[BaseMessage],
    start_index: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    all_chunks: list[dict[str, Any]] = []
    seen_chunk_ids: set[str] = set()

    for msg in messages:
        if not isinstance(msg, ToolMessage):
            continue
        if msg.name != "tool_search_knowledge":
            continue
        payload = parse_tool_message_content(msg.content)
        if not isinstance(payload, dict):
            continue
        results = payload.get("results", [])
        if not isinstance(results, list):
            continue
        for chunk in results:
            if not isinstance(chunk, dict):
                continue
            chunk_id = str(chunk.get("chunk_id", ""))
            if chunk_id and chunk_id in seen_chunk_ids:
                continue
            if chunk_id:
                seen_chunk_ids.add(chunk_id)
            all_chunks.append(chunk)

    citation_models = extract_citations(all_chunks, start_index=start_index)
    citation_dicts: list[dict[str, Any]] = []
    for citation in citation_models:
        citation_dicts.append(citation.model_dump())

    return all_chunks, citation_dicts
