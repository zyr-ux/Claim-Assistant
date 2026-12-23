import asyncio
import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile
from typing import Any

import httpx
import ir_measures
from google import genai
from google.genai.types import HttpOptions, HttpRetryOptions
from langchain_core.rate_limiters import InMemoryRateLimiter
from ragas.embeddings import GoogleEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerCorrectness, Faithfulness

from claim_assistant.config.genai import GEMINI_MAX_ATTEMPTS, GEMINI_TIMEOUT_SECONDS
from claim_assistant.config.settings import (
    EVALUATION_DATA_DIR,
    GEMINI_API_KEY,
    GEMINI_CHAT_MODEL,
    GEMINI_EMBEDDING_MODEL,
    STORAGE_DIR,
)
from claim_assistant.rag.answer_generator import format_context, generate_grounded_answer
from claim_assistant.retrieval.retriever import hybrid_retrieve

EVALUATION_REPORT_PATH = STORAGE_DIR / "evaluation_scorecard.json"
EVALUATION_REQUESTS_PER_MINUTE = int(os.getenv("GEMINI_EVALUATION_RPM", "12"))
if EVALUATION_REQUESTS_PER_MINUTE <= 0:
    raise ValueError("GEMINI_EVALUATION_RPM must be a positive integer.")
_gemini_chat_limiter = InMemoryRateLimiter(
    requests_per_second=EVALUATION_REQUESTS_PER_MINUTE / 60,
    max_bucket_size=1,
)
RETRIEVAL_MEASURES = {
    "precision_at_k": ir_measures.P,
    "recall_at_k": ir_measures.R,
    "ndcg_at_k": ir_measures.nDCG,
    "mrr_at_k": ir_measures.RR,
}


def _pace_gemini_chat_request(request: httpx.Request) -> None:
    path = request.url.path
    if request.method == "POST" and path.endswith((":generateContent", ":streamGenerateContent", "/interactions")):
        _gemini_chat_limiter.acquire()


def _load_golden_questions() -> list[dict[str, Any]]:
    path = EVALUATION_DATA_DIR / "rag_golden_questions.json"
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _score_retrieval(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int) -> dict[str, float | None]:
    if not expected_doc_ids:
        return dict.fromkeys(RETRIEVAL_MEASURES)
    measures = {name: measure @ k for name, measure in RETRIEVAL_MEASURES.items()}
    ranked_ids = dict.fromkeys(retrieved_doc_ids)
    run = {doc_id: -rank for rank, doc_id in enumerate(ranked_ids)}
    qrels = dict.fromkeys(expected_doc_ids, 1)
    scores = ir_measures.calc_aggregate(list(measures.values()), {"q": qrels}, {"q": run})
    return {name: scores[measure] for name, measure in measures.items()}


async def _score_answers(
    samples: list[tuple[str, str, list[str], str]],
) -> list[dict[str, float | None]]:
    options = HttpOptions(
        timeout=GEMINI_TIMEOUT_SECONDS * 1000,
        retry_options=HttpRetryOptions(attempts=GEMINI_MAX_ATTEMPTS),
        client_args={"event_hooks": {"request": [_pace_gemini_chat_request]}},
    )
    with genai.Client(api_key=GEMINI_API_KEY, http_options=options) as client:
        async with client.aio:
            judge = llm_factory(GEMINI_CHAT_MODEL, provider="google", client=client, adapter="instructor")
            faithfulness = Faithfulness(llm=judge)
            correctness = AnswerCorrectness(
                llm=judge, embeddings=GoogleEmbeddings(client=client, model=GEMINI_EMBEDDING_MODEL)
            )
            scores = []
            for question, answer, contexts, reference in samples:
                grounded = None
                correct = None
                if answer.strip() and not answer.lstrip().lower().startswith("insufficient evidence"):
                    if contexts:
                        result = await faithfulness.ascore(
                            user_input=question, response=answer, retrieved_contexts=contexts
                        )
                        grounded = float(result.value)
                    if reference:
                        result = await correctness.ascore(user_input=question, response=answer, reference=reference)
                        correct = float(result.value)
                elif reference:
                    correct = 0.0
                scores.append(
                    {
                        "faithfulness": grounded if grounded is not None and math.isfinite(grounded) else None,
                        "answer_correctness": correct if correct is not None and math.isfinite(correct) else None,
                    }
                )
    return scores


def _save_scorecard(report_path: Path, report: dict[str, Any]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=report_path.parent, delete=False) as file:
        pending_path = Path(file.name)
    try:
        pending_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        pending_path.replace(report_path)
    finally:
        pending_path.unlink(missing_ok=True)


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
    answerable = [item for item in questions if not item.get("unanswerable")]
    per_question: list[dict[str, Any]] = []
    samples = []
    for item in answerable:
        question = item["question"]
        chunks = hybrid_retrieve(query=question, role="claims_reviewer", top_k=top_k)
        document_ids = [
            str(chunk.get("metadata", {}).get("document_id") or chunk.get("document_id") or "").strip()
            for chunk in chunks
        ]
        retrieval_scores = _score_retrieval(
            [doc_id for doc_id in document_ids if doc_id], item.get("expected_sources", []), top_k
        )
        answer, _ = generate_grounded_answer(question=question, chunks=chunks, request_hook=_pace_gemini_chat_request)
        contexts = [format_context(chunks)] if chunks else []
        samples.append((question, answer, contexts, item.get("reference_answer", "").strip()))
        per_question.append({"id": item["id"], "question": question, **retrieval_scores})

    answer_scores = asyncio.run(_score_answers(samples)) if samples else []
    for row, scores in zip(per_question, answer_scores, strict=True):
        row.update(scores)

    metrics = {}
    coverage = {}
    for name in (*RETRIEVAL_MEASURES, "faithfulness", "answer_correctness"):
        values = [row[name] for row in per_question if row[name] is not None]
        metrics[name] = round(mean(values), 4) if values else None
        coverage[name] = len(values)
        for row in per_question:
            if row[name] is not None:
                row[name] = round(row[name], 4)

    report: dict[str, Any] = {
        "evaluated_at": datetime.now(UTC).isoformat(),
        "top_k": top_k,
        "golden_questions": {
            "total": len(questions),
            "answerable": len(answerable),
            "unanswerable": len(questions) - len(answerable),
        },
        "metrics": metrics,
        "metric_question_counts": coverage,
        "per_question": per_question,
    }

    _save_scorecard(report_path, report)

    report["ok"] = True
    report["has_results"] = True
    return report
