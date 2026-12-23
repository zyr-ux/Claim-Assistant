import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from claim_assistant.config.settings import (
    EVALUATION_DATA_DIR,
    GEMINI_API_KEY,
    STORAGE_DIR,
)
from claim_assistant.rag.answer_generator import generate_grounded_answer
from claim_assistant.retrieval.retriever import hybrid_retrieve

EVALUATION_REPORT_PATH = STORAGE_DIR / "evaluation_scorecard.json"


def _load_golden_questions() -> list[dict[str, Any]]:
    path = EVALUATION_DATA_DIR / "rag_golden_questions.json"
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _compute_recall_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int = 5) -> float:
    if not expected_doc_ids:
        return 1.0
    top_ids = set(retrieved_doc_ids[:k])
    hits = 0
    for doc_id in expected_doc_ids:
        if doc_id in top_ids:
            hits += 1
    return hits / len(expected_doc_ids)


def _compute_precision_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int = 5) -> float:
    top_ids = retrieved_doc_ids[:k]
    if not top_ids:
        return 0.0
    expected_set = set(expected_doc_ids)
    hits = 0
    for doc_id in top_ids:
        if doc_id in expected_set:
            hits += 1
    return hits / len(top_ids)


def _safe_average(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def get_latest_evaluation_scorecard(report_path: Path = EVALUATION_REPORT_PATH) -> dict[str, Any]:
    questions = _load_golden_questions()
    total_questions = len(questions)
    unanswerable_count = 0
    for item in questions:
        if item.get("unanswerable"):
            unanswerable_count += 1
    answerable_count = total_questions - unanswerable_count

    if not report_path.exists():
        return {
            "ok": True,
            "has_results": False,
            "golden_questions": {
                "total": total_questions,
                "answerable": answerable_count,
                "unanswerable": unanswerable_count,
            },
            "metrics": {},
            "per_question": [],
            "evaluated_at": None,
        }

    with report_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    data["ok"] = True
    data["has_results"] = True
    return data


def run_rag_evaluation(top_k: int = 5, report_path: Path = EVALUATION_REPORT_PATH) -> dict[str, Any]:
    if not GEMINI_API_KEY:
        return {
            "ok": False,
            "error_code": "MISSING_API_KEY",
            "message": "GEMINI_API_KEY is not configured in the environment.",
        }

    questions = _load_golden_questions()
    answerable_count = 0
    unanswerable_count = 0

    recalls: list[float] = []
    precisions: list[float] = []
    abstention_correct = 0
    per_question: list[dict[str, Any]] = []

    for item in questions:
        question_id = str(item.get("id", ""))
        question_text = str(item.get("question", ""))
        is_unanswerable = bool(item.get("unanswerable", False))
        expected_sources: list[str] = list(item.get("expected_sources", []))

        retrieved_chunks = hybrid_retrieve(
            query=question_text,
            role="claims_reviewer",
            top_k=top_k,
        )
        retrieved_doc_ids: list[str] = []
        for src in retrieved_chunks:
            metadata = src.get("metadata", {})
            doc_id = str(metadata.get("document_id", src.get("document_id", ""))).strip()
            if doc_id:
                retrieved_doc_ids.append(doc_id)

        if is_unanswerable:
            unanswerable_count += 1
            answer_text, _ = generate_grounded_answer(
                question=question_text,
                chunks=retrieved_chunks,
            )
            abstained = "insufficient evidence" in answer_text.lower()
            if abstained:
                abstention_correct += 1
            per_question.append(
                {
                    "id": question_id,
                    "question": question_text,
                    "type": "unanswerable",
                    "precision_at_k": None,
                    "recall_at_k": None,
                    "abstained": abstained,
                }
            )
            continue

        answerable_count += 1
        precision_val = _compute_precision_at_k(retrieved_doc_ids, expected_sources, k=top_k)
        recall_val = _compute_recall_at_k(retrieved_doc_ids, expected_sources, k=top_k)

        precisions.append(precision_val)
        recalls.append(recall_val)

        per_question.append(
            {
                "id": question_id,
                "question": question_text,
                "type": "answerable",
                "precision_at_k": round(precision_val, 4),
                "recall_at_k": round(recall_val, 4),
                "abstained": False,
            }
        )

    accuracy: float | None = None
    if unanswerable_count > 0:
        accuracy = round(abstention_correct / unanswerable_count, 4)

    report: dict[str, Any] = {
        "evaluated_at": datetime.now(UTC).isoformat(),
        "top_k": top_k,
        "golden_questions": {
            "total": len(questions),
            "answerable": answerable_count,
            "unanswerable": unanswerable_count,
        },
        "metrics": {
            "precision_at_k": _safe_average(precisions),
            "recall_at_k": _safe_average(recalls),
            "accuracy": accuracy,
        },
        "per_question": per_question,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    report["ok"] = True
    report["has_results"] = True
    return report
