from knowledge_hub.agents.assessment_agent.assessment_graph import (
    analyze_evidence_findings,
    analyze_policy_findings,
)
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


def test_assessment_specialists_use_offset_numbered_citations() -> None:
    captured_prompts: list[str] = []

    class _StubLLM:
        def invoke(self, prompt: str) -> str:
            captured_prompts.append(prompt)
            return "Finding [4]."

    policy_chunks = [
        {"text": "Policy chunk", "metadata": {"document_id": "POL-001", "source_type": "policy"}}
    ]
    sop_chunks = [
        {"text": "SOP chunk", "metadata": {"document_id": "SOP-001", "source_type": "sop"}}
    ]

    analyze_policy_findings(
        claim={"damage_type": "bumper"},
        policy_check={"coverage_result": "covered", "policy_type": "comprehensive"},
        rag_chunks=policy_chunks,
        llm_client=_StubLLM(),
        citation_start_index=1,
    )
    analyze_evidence_findings(
        claim={"damage_type": "bumper", "evidence_present": ["photos"], "evidence_missing": []},
        rag_chunks=sop_chunks,
        llm_client=_StubLLM(),
        citation_start_index=4,
    )
    offset_citations = extract_citations(sop_chunks, start_index=4)

    assert "[1] [POL-001 | policy | Untitled]" in captured_prompts[0]
    assert "[4] [SOP-001 | sop | Untitled]" in captured_prompts[1]
    assert "chunk number in square brackets" in captured_prompts[0]
    assert "chunk number in square brackets" in captured_prompts[1]
    assert offset_citations[0].index == 4
