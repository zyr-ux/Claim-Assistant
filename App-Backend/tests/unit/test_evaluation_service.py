import json
from pathlib import Path

from claim_assistant.services.evaluation_service import (
    _compute_precision_at_k,
    _compute_recall_at_k,
    get_latest_evaluation_scorecard,
)


def test_precision_and_recall_at_k() -> None:
    retrieved = ["POL-001", "SOP-002", "POL-003", "HIST-001", "SOP-005"]
    expected = ["POL-001", "POL-003"]
    assert _compute_recall_at_k(retrieved, expected, k=5) == 1.0
    assert _compute_precision_at_k(retrieved, expected, k=5) == 0.4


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
