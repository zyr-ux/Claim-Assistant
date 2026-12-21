import os
import sqlite3
import threading
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import chromadb
from langgraph.checkpoint.sqlite import SqliteSaver

from claim_assistant.config.settings import CHROMA_COLLECTION_NAME, CHROMA_DIR, SQLITE_DB_PATH

_CHROMA_CLIENTS: dict[str, Any] = {}
_CHECKPOINTERS: dict[str, SqliteSaver] = {}
_CHECKPOINTER_LOCK = threading.Lock()
_SQLITE_SETUP_LOCK = threading.Lock()
_WRITE_THREAD_LOCK = threading.Lock()


def get_sqlite_connection(db_path: Path | None = None) -> sqlite3.Connection:
    target = db_path
    if target is None:
        target = SQLITE_DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    try:
        conn.execute("PRAGMA busy_timeout=5000")
        with _SQLITE_SETUP_LOCK:
            if conn.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
                conn.execute("PRAGMA journal_mode=WAL")
    except Exception:
        conn.close()
        raise
    conn.row_factory = sqlite3.Row
    return conn


def get_checkpointer(db_path: Path | None = None) -> SqliteSaver:
    target = db_path
    if target is None:
        target = SQLITE_DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    cache_key = str(target.resolve())
    with _CHECKPOINTER_LOCK:
        if cache_key not in _CHECKPOINTERS:
            conn = get_sqlite_connection(target)
            saver = SqliteSaver(conn)
            saver.setup()
            _CHECKPOINTERS[cache_key] = saver
        return _CHECKPOINTERS[cache_key]


def get_chroma_client(persist_dir: Path | None = None) -> Any:
    target_dir = persist_dir
    if target_dir is None:
        target_dir = CHROMA_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    cache_key = str(target_dir.resolve())
    if cache_key not in _CHROMA_CLIENTS:
        _CHROMA_CLIENTS[cache_key] = chromadb.PersistentClient(path=str(target_dir))
    return _CHROMA_CLIENTS[cache_key]


def reset_chroma_client(persist_dir: Path | None = None) -> None:
    target_dir = persist_dir
    if target_dir is None:
        target_dir = CHROMA_DIR
    cache_key = str(target_dir.resolve())
    _CHROMA_CLIENTS.pop(cache_key, None)


def get_chroma_collection(
    collection_name: str = CHROMA_COLLECTION_NAME,
    persist_dir: Path | None = None,
) -> Any:
    client = get_chroma_client(persist_dir=persist_dir)
    return client.get_or_create_collection(name=collection_name)


@contextmanager
def chroma_write_lock(persist_dir: Path | None = None) -> Generator[None]:
    target_dir = persist_dir
    if target_dir is None:
        target_dir = CHROMA_DIR
    resolved_dir = target_dir.resolve()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    lock_path = resolved_dir.parent / f".{resolved_dir.name}.lock"

    with _WRITE_THREAD_LOCK:
        with lock_path.open("a+b") as lock_file:
            if lock_path.stat().st_size == 0:
                lock_file.write(b"\0")
                lock_file.flush()
            lock_file.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl

                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                lock_file.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
