import sqlite3
from pathlib import Path
from typing import Any

import chromadb

from knowledge_hub.config.settings import CHROMA_COLLECTION_NAME, CHROMA_DIR, SQLITE_DB_PATH


def get_sqlite_connection(db_path: Path | None = None) -> sqlite3.Connection:
    target = db_path
    if target is None:
        target = SQLITE_DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    return conn


def get_chroma_collection(
    collection_name: str = CHROMA_COLLECTION_NAME,
    persist_dir: Path | None = None,
) -> Any:
    target_dir = persist_dir
    if target_dir is None:
        target_dir = CHROMA_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(target_dir))
    return client.get_or_create_collection(name=collection_name)
