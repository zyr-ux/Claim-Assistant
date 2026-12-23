from pathlib import Path

import pytest

from claim_assistant.cache import retrieval_cache
from claim_assistant.cache.retrieval_cache import (
    CORPUS_CACHE,
    RETRIEVAL_CACHE,
    clear_retrieval_cache,
    get_cache_generation,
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


def test_query_cache_evicts_least_recently_used_and_rejects_stale_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_retrieval_cache()
    monkeypatch.setattr(retrieval_cache, "_MAX_RETRIEVAL_ENTRIES", 2)
    first = ("windscreen", "claims_officer", 5, (), "test_col", str(tmp_path))
    second = ("bumper", "claims_officer", 5, (), "test_col", str(tmp_path))
    third = ("mirror", "claims_officer", 5, (), "test_col", str(tmp_path))
    generation = get_cache_generation()

    set_cached_retrieval(first, [], generation)
    set_cached_retrieval(second, [], generation)
    assert get_cached_retrieval(first) == []
    set_cached_retrieval(third, [], generation)
    assert get_cached_retrieval(second) is None
    assert get_cached_retrieval(first) == []

    clear_retrieval_cache()
    set_cached_retrieval(first, [], generation)
    assert get_cached_retrieval(first) is None
