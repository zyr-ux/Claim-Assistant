from knowledge_hub.rag.answer_generator import generate_grounded_answer


def test_answer_abstains_when_no_context() -> None:
    answer, citations = generate_grounded_answer(
        question="What is the coverage for space rockets?",
        chunks=[],
    )
    assert "Insufficient evidence" in answer
    assert citations == []
