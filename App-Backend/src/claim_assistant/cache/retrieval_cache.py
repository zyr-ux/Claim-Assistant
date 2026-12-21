from typing import Any

CORPUS_CACHE: dict[tuple[str, str], list[dict[str, Any]]] = {}
RETRIEVAL_CACHE: dict[tuple[str, str, int, tuple[str, ...], str, str], list[dict[str, Any]]] = {}


def get_cached_corpus(key: tuple[str, str]) -> list[dict[str, Any]] | None:
    if key in CORPUS_CACHE:
        return list(CORPUS_CACHE[key])
    return None


def set_cached_corpus(key: tuple[str, str], chunks: list[dict[str, Any]]) -> None:
    CORPUS_CACHE[key] = list(chunks)


def get_cached_retrieval(
    key: tuple[str, str, int, tuple[str, ...], str, str],
) -> list[dict[str, Any]] | None:
    if key in RETRIEVAL_CACHE:
        return list(RETRIEVAL_CACHE[key])
    return None


def set_cached_retrieval(
    key: tuple[str, str, int, tuple[str, ...], str, str],
    results: list[dict[str, Any]],
) -> None:
    RETRIEVAL_CACHE[key] = list(results)


def clear_retrieval_cache() -> None:
    CORPUS_CACHE.clear()
    RETRIEVAL_CACHE.clear()
