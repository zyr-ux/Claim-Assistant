import os
import threading
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from sqlite3 import Connection as SQLiteConnection
from typing import Any, cast

import chromadb
from langgraph.checkpoint.sqlite import SqliteSaver
from sqlalchemy import URL, Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from claim_assistant.config.settings import CHROMA_COLLECTION_NAME, CHROMA_DIR, SQLITE_DB_PATH
from claim_assistant.models import Base

_CHROMA_CLIENTS: dict[str, Any] = {}
_ENGINES: dict[Path, Engine] = {}
_SESSION_FACTORIES: dict[Path, sessionmaker[Session]] = {}
_CHECKPOINTERS: dict[Path, SqliteSaver] = {}
_DATABASE_LOCK = threading.RLock()
_WRITE_THREAD_LOCK = threading.Lock()


def _create_sqlite_engine(target: Path) -> Engine:
    target.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(URL.create("sqlite+pysqlite", database=str(target)), connect_args={"timeout": 5})

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection: SQLiteConnection, _: object) -> None:
        connection.execute("PRAGMA foreign_keys=ON").close()

    try:
        with engine.begin() as connection:
            if connection.exec_driver_sql("PRAGMA journal_mode").scalar() != "wal":
                connection.exec_driver_sql("PRAGMA journal_mode=WAL").close()
            # Serialize the schema check and creation across processes.
            connection.exec_driver_sql("BEGIN IMMEDIATE")
            Base.metadata.create_all(connection)
    except Exception:
        engine.dispose()
        raise
    return engine


def get_engine(db_path: Path | None = None) -> Engine:
    target = (db_path or SQLITE_DB_PATH).resolve()
    with _DATABASE_LOCK:
        if target not in _ENGINES:
            _ENGINES[target] = _create_sqlite_engine(target)
        return _ENGINES[target]


def get_session_factory(db_path: Path | None = None) -> sessionmaker[Session]:
    target = (db_path or SQLITE_DB_PATH).resolve()
    with _DATABASE_LOCK:
        if target not in _SESSION_FACTORIES:
            _SESSION_FACTORIES[target] = sessionmaker(get_engine(target), expire_on_commit=False)
        return _SESSION_FACTORIES[target]


def get_checkpointer(db_path: Path | None = None) -> SqliteSaver:
    target = (db_path or SQLITE_DB_PATH).resolve()
    with _DATABASE_LOCK:
        if target not in _CHECKPOINTERS:
            connection = get_engine(target).raw_connection()
            # Keep LangGraph's long-lived connection out of the ORM pool.
            connection.detach()
            _CHECKPOINTERS[target] = SqliteSaver(cast(SQLiteConnection, connection))
        return _CHECKPOINTERS[target]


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
