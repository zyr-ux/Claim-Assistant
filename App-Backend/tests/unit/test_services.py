import json
from pathlib import Path
from typing import Any

from claim_assistant.services.claim_service import assess_claim, fetch_claim_details, stream_claim_assessment
from claim_assistant.services.knowledge_service import ingest_knowledge_corpus, query_knowledge_base
from claim_assistant.services.review_service import (
    get_case_audit_timeline,
    get_review_details,
    submit_claim_for_review,
    submit_review_decision,
)


class _StubGraph:
    def invoke(self, state: Any, config: dict[str, Any] | None = None) -> dict[str, Any]:
        del config
        if isinstance(state, dict):
            return {
                "claim_id": state["claim_id"],
                "recommendation": "ready_for_human_review",
                "summary": "Stub summary",
                "error": None,
            }
        return {"human_decision": {"decision": "approve"}}

    def stream(
        self,
        state: dict[str, Any],
        config: dict[str, Any] | None = None,
        stream_mode: str = "updates",
    ):
        del config, stream_mode
        yield {"load_claim": {"claim": {"claim_id": state["claim_id"]}}}
        yield {"prepare_assessment": {"recommendation": "ready_for_human_review"}}


def test_fetch_claim_details_and_invalid() -> None:
    found = fetch_claim_details("CLM-1001")
    assert found["ok"] is True
    assert found["claim_id"] == "CLM-1001"

    missing = fetch_claim_details("CLM-9999")
    assert missing["ok"] is False
    assert missing["error_code"] == "CLAIM_NOT_FOUND"


def test_assess_and_stream_claim_service(tmp_path: Path) -> None:
    db = tmp_path / "svc.db"
    stub = _StubGraph()

    invalid = assess_claim(claim_id="", thread_id="t-1", graph=stub, db_path=db)
    assert invalid["ok"] is False
    assert invalid["error_code"] == "INVALID_INPUT"

    result = assess_claim(claim_id="CLM-1001", thread_id="t-1", graph=stub, db_path=db)
    assert result["ok"] is True
    assert result["recommendation"] == "ready_for_human_review"

    events = list(stream_claim_assessment(claim_id="CLM-1001", thread_id="t-1", graph=stub, db_path=db))
    assert len(events) == 2
    assert events[0]["node"] == "load_claim"


def test_query_knowledge_base_validation_and_abstain(monkeypatch: Any, offline_llm: None) -> None:
    del offline_llm
    invalid = query_knowledge_base("   ")
    assert invalid["ok"] is False
    assert invalid["error_code"] == "INVALID_INPUT"

    def _empty_retrieve(**kwargs: Any) -> list[dict[str, Any]]:
        del kwargs
        return []

    monkeypatch.setattr("claim_assistant.agents.chat_agent.chat_graph.hybrid_retrieve", _empty_retrieve)
    abstain = query_knowledge_base("What is covered?")
    assert abstain["ok"] is True
    assert "Insufficient evidence" in abstain["answer"]

    redirected = query_knowledge_base("Please assess CLM-1001")
    assert redirected["ok"] is True
    assert redirected["route"] == "claim_assessment"
    assert "Assessment tab" in redirected["answer"]
    assert "CLM-1001" in redirected["answer"]
    assert redirected["citations"] == []


def test_review_service_lifecycle(tmp_path: Path, monkeypatch: Any, offline_llm: None) -> None:
    db = tmp_path / "review_svc.db"
    def empty_retrieve(**_: Any) -> list[dict[str, Any]]:
        return []

    monkeypatch.setattr("claim_assistant.agents.assessment_agent.nodes.hybrid_retrieve", empty_retrieve)
    assessment = assess_claim("CLM-1001", "t-rev-1", db_path=db)

    submitted = submit_claim_for_review(
        claim_id="CLM-1001",
        thread_id="t-rev-1",
        ai_recommendation=assessment["recommendation"],
        summary=assessment["summary"],
        idempotency_key="idem-1",
        db_path=db,
    )
    assert submitted["ok"] is True
    review_id = submitted["review"]["review_id"]

    fetched = get_review_details(review_id, db_path=db)
    assert fetched["ok"] is True

    bad_decision = submit_review_decision(
        review_id=review_id,
        thread_id="t-rev-1",
        decision="unknown",
        reviewer_id="rev-1",
        db_path=db,
    )
    assert bad_decision["ok"] is False
    assert bad_decision["error_code"] == "INVALID_DECISION"

    resumed = submit_review_decision(
        review_id=review_id,
        thread_id="t-rev-1",
        decision="approve",
        reviewer_id="rev-1",
        db_path=db,
    )
    assert resumed["ok"] is True

    timeline = get_case_audit_timeline("CLM-1001", db_path=db)
    assert len(timeline) == 3


class _StubEmbeddings:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for _ in texts:
            vectors.append([0.1, 0.2, 0.3, 0.4])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        del text
        return [0.1, 0.2, 0.3, 0.4]


def test_ingest_knowledge_corpus_and_reindex(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    docs_dir = data_dir / "policies"
    docs_dir.mkdir(parents=True)
    doc_path = docs_dir / "pol_001.txt"
    doc_path.write_text("Comprehensive motor policy covers windscreen damage.", encoding="utf-8")

    meta_path = tmp_path / "metadata.json"
    meta_entries = [
        {
            "document_id": "POL-001",
            "file_txt_mirror": "policies/pol_001.txt",
            "source_type": "policy",
            "title": "Comprehensive Policy",
            "effective_date": "2026-01-01",
            "version": "1.0",
            "department": "claims",
            "access_level": "shared",
        }
    ]
    meta_path.write_text(json.dumps(meta_entries), encoding="utf-8")

    chroma_dir = tmp_path / "chroma"
    embeddings = _StubEmbeddings()

    full_result = ingest_knowledge_corpus(
        data_dir=data_dir,
        metadata_path=meta_path,
        collection_name="test_svc_ingest",
        persist_dir=chroma_dir,
        embeddings_client=embeddings,
    )
    assert full_result["ok"] is True
    assert full_result["valid_documents"] == 1
    assert full_result["indexed_chunks"] >= 1
    assert full_result["metadata_errors"] == []

    reindex_result = ingest_knowledge_corpus(
        data_dir=data_dir,
        metadata_path=meta_path,
        collection_name="test_svc_ingest",
        persist_dir=chroma_dir,
        embeddings_client=embeddings,
        document_id="POL-001",
    )
    assert reindex_result["ok"] is True
    assert reindex_result["indexed_chunks"] >= 1

    blank_doc_id = ingest_knowledge_corpus(
        data_dir=data_dir,
        metadata_path=meta_path,
        collection_name="test_svc_ingest",
        persist_dir=chroma_dir,
        embeddings_client=embeddings,
        document_id="   ",
    )
    assert blank_doc_id["ok"] is False
    assert blank_doc_id["error_code"] == "INVALID_INPUT"
