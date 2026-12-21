from collections import OrderedDict
from threading import Lock
from typing import Any

from langchain_core.retrievers import BaseRetriever

type CorpusKey = tuple[str, str]
type RetrievalKey = tuple[str, str, int, tuple[str, ...], str, str]
type LexicalKey = tuple[CorpusKey, str, tuple[str, ...]]

_MAX_RETRIEVAL_ENTRIES = 256
_MAX_LEXICAL_ENTRIES = 32
_LOCK = Lock()
_generation = 0

CORPUS_CACHE: dict[CorpusKey, list[dict[str, Any]]] = {}
RETRIEVAL_CACHE: OrderedDict[RetrievalKey, list[dict[str, Any]]] = OrderedDict()
_LEXICAL_CACHE: OrderedDict[LexicalKey, BaseRetriever] = OrderedDict()


def get_cache_generation() -> int:
    with _LOCK:
        return _generation


def get_cached_corpus(key: CorpusKey) -> list[dict[str, Any]] | None:
    with _LOCK:
        chunks = CORPUS_CACHE.get(key)
        return list(chunks) if chunks is not None else None


def set_cached_corpus(key: CorpusKey, chunks: list[dict[str, Any]], generation: int | None = None) -> None:
    with _LOCK:
        if generation is None or generation == _generation:
            CORPUS_CACHE[key] = list(chunks)


def get_cached_retrieval(key: RetrievalKey) -> list[dict[str, Any]] | None:
    with _LOCK:
        results = RETRIEVAL_CACHE.get(key)
        if results is None:
            return None
        RETRIEVAL_CACHE.move_to_end(key)
        return list(results)


def set_cached_retrieval(
    key: RetrievalKey,
    results: list[dict[str, Any]],
    generation: int | None = None,
) -> None:
    with _LOCK:
        if generation is not None and generation != _generation:
            return
        RETRIEVAL_CACHE[key] = list(results)
        RETRIEVAL_CACHE.move_to_end(key)
        if len(RETRIEVAL_CACHE) > _MAX_RETRIEVAL_ENTRIES:
            RETRIEVAL_CACHE.popitem(last=False)


def get_cached_lexical(key: LexicalKey) -> BaseRetriever | None:
    with _LOCK:
        retriever = _LEXICAL_CACHE.get(key)
        if retriever is not None:
            _LEXICAL_CACHE.move_to_end(key)
        return retriever


def set_cached_lexical(key: LexicalKey, retriever: BaseRetriever, generation: int) -> None:
    with _LOCK:
        if generation != _generation:
            return
        _LEXICAL_CACHE[key] = retriever
        _LEXICAL_CACHE.move_to_end(key)
        if len(_LEXICAL_CACHE) > _MAX_LEXICAL_ENTRIES:
            _LEXICAL_CACHE.popitem(last=False)


def clear_retrieval_cache() -> None:
    global _generation
    with _LOCK:
        _generation += 1
        CORPUS_CACHE.clear()
        RETRIEVAL_CACHE.clear()
        _LEXICAL_CACHE.clear()
