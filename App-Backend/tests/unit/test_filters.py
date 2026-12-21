from claim_assistant.retrieval.filters import build_chroma_where_filter, filter_chunks_by_role_and_source
from claim_assistant.retrieval.fusion import reciprocal_rank_fusion


def test_fail_closed_role_filter() -> None:
    assert build_chroma_where_filter(role="unknown_role") is None
    items = [
        {"chunk_id": "1", "metadata": {"access_level": "shared", "source_type": "policy"}},
        {"chunk_id": "2", "metadata": {"access_level": "reviewer", "source_type": "sop"}},
    ]
    officer_items = filter_chunks_by_role_and_source(items, role="claims_officer")
    assert len(officer_items) == 1
    assert officer_items[0]["chunk_id"] == "1"

    reviewer_items = filter_chunks_by_role_and_source(items, role="claims_reviewer")
    assert len(reviewer_items) == 2

    unknown_items = filter_chunks_by_role_and_source(items, role="guest")
    assert unknown_items == []


def test_reciprocal_rank_fusion_combines_lists() -> None:
    list_a = [{"chunk_id": "c1", "text": "a"}, {"chunk_id": "c2", "text": "b"}]
    list_b = [{"chunk_id": "c2", "text": "b"}, {"chunk_id": "c3", "text": "c"}]
    fused = reciprocal_rank_fusion([list_a, list_b], k=60, top_k=3)
    assert fused[0]["chunk_id"] == "c2"
    assert len(fused) == 3
