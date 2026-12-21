from langchain_core.messages import ToolMessage

from claim_assistant.agents.react_loop import extract_chunks_and_citations_from_messages
from claim_assistant.rag.answer_generator import format_context
from claim_assistant.rag.citations import extract_citations, filter_citations_by_answer
from claim_assistant.rag.prompts import build_rag_prompt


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
    assert "chunk numbers in square brackets (e.g., [1], [1][2]; never [1, 2] or [POL-001])" in prompt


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


def test_filter_citations_by_answer_keeps_and_renumbers_referenced_indices() -> None:
    citations = [
        {"index": 1, "document_id": "CLM-1001"},
        {"index": 2, "document_id": "CLM-1002"},
        {"index": 3, "document_id": "CLM-1003"},
    ]

    text_single, filtered_single = filter_citations_by_answer("Chosen claim is CLM-1001 [1].", citations)
    assert text_single == "Chosen claim is CLM-1001 [1]."
    assert len(filtered_single) == 1
    assert filtered_single[0]["document_id"] == "CLM-1001"

    text_sparse, filtered_sparse = filter_citations_by_answer("See [3] and [1] and [99] for details.", citations)
    assert text_sparse == "See [1] and [2] and [99] for details."
    assert len(filtered_sparse) == 2
    assert filtered_sparse[0]["index"] == 1
    assert filtered_sparse[0]["document_id"] == "CLM-1003"
    assert filtered_sparse[1]["index"] == 2
    assert filtered_sparse[1]["document_id"] == "CLM-1001"


def test_filter_citations_by_answer_returns_empty_when_unreferenced_or_empty() -> None:
    models = extract_citations(
        [
            {
                "text": "Claim details.",
                "metadata": {"document_id": "CLM-1001", "title": "Claim 1001", "source_type": "historical_claim"},
            },
            {
                "text": "Second claim details.",
                "metadata": {"document_id": "CLM-1002", "title": "Claim 1002", "source_type": "historical_claim"},
            },
        ]
    )

    abstain_text, abstain_citations = filter_citations_by_answer(
        "Insufficient evidence in the available documents.", models
    )
    assert abstain_text == "Insufficient evidence in the available documents."
    assert abstain_citations == []

    second_only_text, second_only_citations = filter_citations_by_answer("Only [2] applies.", models)
    assert second_only_text == "Only [1] applies."
    assert len(second_only_citations) == 1
    assert second_only_citations[0].index == 1
    assert second_only_citations[0].document_id == "CLM-1002"

    assert filter_citations_by_answer("", models) == ("", [])
    assert filter_citations_by_answer("See [1].", []) == ("See [1].", [])
