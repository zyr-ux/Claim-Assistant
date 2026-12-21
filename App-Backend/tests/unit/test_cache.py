from pathlib import Path

from claim_assistant.cache.retrieval_cache import (
    CORPUS_CACHE,
    RETRIEVAL_CACHE,
    clear_retrieval_cache,
    get_cached_corpus,
    get_cached_retrieval,
    set_cached_corpus,
    set_cached_retrieval,
)


def test_retrieval_and_corpus_cache_roundtrip_and_clear(tmp_path: Path) -> None:
    clear_retrieval_cache()
    corpus_key = (str(tmp_path), "test_col")
    officer_key = ("windscreen", "claims_officer", 5, (), "test_col", str(tmp_path))
    reviewer_key = ("windscreen", "claims_reviewer", 5, (), "test_col", str(tmp_path))

    assert get_cached_corpus(corpus_key) is None
    assert get_cached_retrieval(officer_key) is None

    chunks = [{"chunk_id": "POL-001-chunk-0", "text": "Windscreen coverage", "metadata": {"access_level": "shared"}}]
    set_cached_corpus(corpus_key, chunks)
    set_cached_retrieval(officer_key, chunks)

    cached_corpus = get_cached_corpus(corpus_key)
    cached_results = get_cached_retrieval(officer_key)
    assert cached_corpus is not None
    assert len(cached_corpus) == 1
    assert cached_results is not None
    assert cached_results[0]["chunk_id"] == "POL-001-chunk-0"

    assert get_cached_retrieval(reviewer_key) is None

    clear_retrieval_cache()
    assert len(CORPUS_CACHE) == 0
    assert len(RETRIEVAL_CACHE) == 0
