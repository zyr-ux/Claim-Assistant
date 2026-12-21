import json
from typing import Any

from claim_assistant.config.settings import EVALUATION_DATA_DIR
from claim_assistant.rag.answer_generator import generate_grounded_answer


def compute_citation_validity(citations: list[Any], supplied_chunks: list[dict[str, Any]]) -> float:
    if not citations:
        return 0.0
    valid_ids: set[str] = set()
    for chunk in supplied_chunks:
        metadata = chunk.get("metadata", {})
        doc_id = metadata.get("document_id")
        if doc_id:
            valid_ids.add(str(doc_id))

    valid_count = 0
    for citation in citations:
        doc_id = getattr(citation, "document_id", None)
        if doc_id is None and isinstance(citation, dict):
            doc_id = citation.get("document_id")
        if doc_id and str(doc_id) in valid_ids:
            valid_count += 1
    return valid_count / len(citations)


def compute_fact_coverage(answer_text: str, expected_facts: list[str]) -> float:
    if not expected_facts:
        return 1.0
    lowered = answer_text.lower()
    matched = 0
    for fact in expected_facts:
        if fact.lower() in lowered:
            matched += 1
    return matched / len(expected_facts)


def compute_abstention_accuracy(results: list[dict[str, Any]]) -> float:
    if not results:
        return 1.0
    correct = 0
    for item in results:
        abstained = "insufficient evidence" in str(item["answer"]).lower()
        if abstained == bool(item["unanswerable"]):
            correct += 1
    return correct / len(results)


def test_answer_abstains_when_no_context() -> None:
    answer, citations = generate_grounded_answer(
        question="What is the coverage for space rockets?",
        chunks=[],
    )
    assert "Insufficient evidence" in answer
    assert citations == []


def test_answer_scorecard_faithfulness_and_abstention() -> None:
    golden_path = EVALUATION_DATA_DIR / "rag_golden_questions.json"
    with golden_path.open("r", encoding="utf-8") as file:
        questions = json.load(file)

    unanswerable_items: list[dict[str, Any]] = []
    for item in questions:
        if item.get("unanswerable"):
            unanswerable_items.append(item)
    assert len(unanswerable_items) == 2

    abstention_results: list[dict[str, Any]] = []
    for item in unanswerable_items:
        ans, cits = generate_grounded_answer(question=str(item["question"]), chunks=[])
        assert cits == []
        abstention_results.append({"answer": ans, "unanswerable": True})

    assert compute_abstention_accuracy(abstention_results) == 1.0

    class _StubLLM:
        def invoke(self, messages: Any) -> Any:
            del messages

            class _Resp:
                content = (
                    "Standard deductible is INR 2000 standard deductible and "
                    "depreciation is 10 percent plastic parts [POL-005]."
                )

            return _Resp()

    supplied_chunks = [
        {
            "chunk_id": "POL-005-chunk-0",
            "text": "INR 2000 standard deductible applies and 10 percent plastic parts depreciation.",
            "metadata": {"document_id": "POL-005", "source_type": "policy"},
        }
    ]
    ans, cits = generate_grounded_answer(
        question="What are the sample deductible and plastic-parts depreciation values?",
        chunks=supplied_chunks,
        llm_client=_StubLLM(),
    )
    assert compute_citation_validity(cits, supplied_chunks) == 1.0
    assert compute_fact_coverage(ans, ["INR 2000 standard deductible", "10 percent plastic parts"]) == 1.0
