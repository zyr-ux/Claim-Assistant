import json
from pathlib import Path

import httpx
import pytest

from claim_assistant.services import evaluation_service
from claim_assistant.services.evaluation_service import get_latest_evaluation_scorecard


def test_run_saves_all_six_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluation_service, "GEMINI_API_KEY", "test")
    questions = [
        {"id": "Q1", "question": "Question?", "expected_sources": ["POL-001"], "reference_answer": "Reference."},
        {"id": "Q2", "question": "Unknown?", "unanswerable": True},
    ]
    chunks = [
        {"document_id": "SOP-002", "text": "Not relevant"},
        {"document_id": "SOP-002", "text": "Still not relevant"},
        {"document_id": "POL-001", "text": "Policy evidence"},
    ]
    monkeypatch.setattr(evaluation_service, "_load_golden_questions", lambda: questions)
    monkeypatch.setattr(evaluation_service, "hybrid_retrieve", lambda **kwargs: chunks)
    def generate_answer(**kwargs: object) -> tuple[str, list]:
        assert kwargs["request_hook"] is evaluation_service._pace_gemini_chat_request
        return "Answer.", []

    monkeypatch.setattr(evaluation_service, "generate_grounded_answer", generate_answer)

    async def score_answers(samples: list[tuple[str, str, list[str], str]]) -> list[dict[str, float]]:
        assert samples == [("Question?", "Answer.", [evaluation_service.format_context(chunks)], "Reference.")]
        return [{"faithfulness": 0.7, "answer_correctness": 0.8}]

    monkeypatch.setattr(evaluation_service, "_score_answers", score_answers)
    report_path = tmp_path / "scorecard.json"
    report = evaluation_service.run_rag_evaluation(top_k=3, report_path=report_path)
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert (
        report["metrics"]
        == saved["metrics"]
        == {
            "precision_at_k": 0.3333,
            "recall_at_k": 1.0,
            "ndcg_at_k": 0.6309,
            "mrr_at_k": 0.5,
            "faithfulness": 0.7,
            "answer_correctness": 0.8,
        }
    )
    assert saved["metric_question_counts"] == dict.fromkeys(saved["metrics"], 1)


def test_evaluation_paces_each_chat_request_without_charging_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = []
    monkeypatch.setattr(evaluation_service._gemini_chat_limiter, "acquire", lambda: requests.append("chat"))
    chat = httpx.Request("POST", "https://example.com/v1beta/models/chat:generateContent")
    embedding = httpx.Request("POST", "https://example.com/v1beta/models/embedding:batchEmbedContents")
    evaluation_service._pace_gemini_chat_request(chat)
    evaluation_service._pace_gemini_chat_request(embedding)
    evaluation_service._pace_gemini_chat_request(chat)
    assert requests == ["chat", "chat"]


def test_get_latest_scorecard_when_missing(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing_scorecard.json"
    result = get_latest_evaluation_scorecard(report_path=missing_path)
    assert result["ok"] is True
    assert result["has_results"] is False
    assert result["golden_questions"]["total"] == 20


def test_get_latest_scorecard_when_present(tmp_path: Path) -> None:
    report_path = tmp_path / "scorecard.json"
    payload = {
        "evaluated_at": "2026-12-23T00:00:00+00:00",
        "golden_questions": {"total": 20, "answerable": 18, "unanswerable": 2},
        "ragas_metrics": {"faithfulness": 0.91, "context_precision": 0.85},
        "retrieval_metrics": {"recall_at_k": 0.88, "precision_at_k": 0.42},
        "answer_metrics": {"abstention_accuracy": 1.0},
        "per_question": [],
    }
    report_path.write_text(json.dumps(payload), encoding="utf-8")

    result = get_latest_evaluation_scorecard(report_path=report_path)
    assert result["ok"] is True
    assert result["has_results"] is True
    assert result["ragas_metrics"]["faithfulness"] == 0.91
    assert result["retrieval_metrics"]["precision_at_k"] == 0.42
