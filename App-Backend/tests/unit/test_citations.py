from langchain_core.messages import ToolMessage

from knowledge_hub.agents.react_loop import extract_chunks_and_citations_from_messages
from knowledge_hub.rag.answer_generator import format_context
from knowledge_hub.rag.citations import extract_citations
from knowledge_hub.rag.prompts import build_rag_prompt


def test_extract_citations_assigns_one_based_indices_and_word_boundary_snippets() -> None:
    long_text = " ".join(["coverage"] * 50)
    chunks = [
        {
            "text": "Short policy rule.",
            "metadata": {
                "document_id": "POL-001",
                "title": "Comprehensive Motor Policy",
                "source_type": "policy",
                "section": "Section 1",
                "page": 2,
            },
        },
        {
            "text": long_text,
            "metadata": {
                "document_id": "SOP-002",
                "title": "Claims SOP",
                "source_type": "sop",
            },
        },
    ]

    citations = extract_citations(chunks)

    assert len(citations) == 2
    assert citations[0].index == 1
    assert citations[0].section == "Section 1"
    assert citations[0].page == 2
    assert citations[0].snippet == "Short policy rule."

    assert citations[1].index == 2
    assert citations[1].snippet.endswith("coverage...")
    assert len(citations[1].snippet) <= 283


def test_extract_citations_handles_empty_chunks() -> None:
    assert extract_citations([]) == []


def test_format_context_and_prompt_use_numbered_chunk_citations() -> None:
    chunks = [
        {
            "text": "Windscreen damage is covered.",
            "metadata": {
                "document_id": "POL-001",
                "title": "Motor Policy",
                "source_type": "policy",
                "section": "Section 2",
                "page": 4,
            },
        }
    ]

    context = format_context(chunks)
    prompt = build_rag_prompt("Is windscreen covered?", context)

    assert "[1] [POL-001 | policy | Motor Policy | Section 2 | Page 4]" in context
    assert "Windscreen damage is covered." in context
    assert "chunk number in square brackets (e.g., [1], [2])" in prompt


def test_extract_chunks_and_citations_from_tool_messages() -> None:
    policy_chunks = [
        {
            "chunk_id": "POL-001-0",
            "text": "Policy chunk",
            "metadata": {"document_id": "POL-001", "source_type": "policy"},
        }
    ]
    sop_chunks = [
        {"chunk_id": "SOP-001-0", "text": "SOP chunk", "metadata": {"document_id": "SOP-001", "source_type": "sop"}}
    ]
    messages = [
        ToolMessage(
            content={"ok": True, "results": policy_chunks},
            name="tool_search_knowledge",
            tool_call_id="call-1",
        ),
        ToolMessage(
            content={"ok": True, "results": sop_chunks},
            name="tool_search_knowledge",
            tool_call_id="call-2",
        ),
    ]

    chunks, citations = extract_chunks_and_citations_from_messages(messages)

    assert len(chunks) == 2
    assert len(citations) == 2
    assert citations[0]["index"] == 1
    assert citations[0]["document_id"] == "POL-001"
    assert citations[1]["index"] == 2
    assert citations[1]["document_id"] == "SOP-001"
