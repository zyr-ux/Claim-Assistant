import shutil
import sys
from pathlib import Path

from claim_assistant.config.logging_config import get_logger
from claim_assistant.config.settings import CHROMA_DIR, SQLITE_DB_PATH

logger = get_logger(__name__)


def delete_file_if_exists(file_path: Path) -> bool:
    if not file_path.exists():
        logger.info("Not found, skipping: %s", file_path)
        return False

    try:
        file_path.unlink()
        logger.info("Deleted file: %s", file_path)
        return True
    except PermissionError as exc:
        logger.error(
            "Permission denied deleting %s (%s). Stop the backend server if running, "
            "or re-run with sudo if Docker created it as root.",
            file_path,
            exc,
        )
        return False


def delete_directory_if_exists(dir_path: Path) -> bool:
    if not dir_path.exists():
        logger.info("Not found, skipping: %s", dir_path)
        return False

    try:
        shutil.rmtree(dir_path)
        logger.info("Deleted directory: %s", dir_path)
        return True
    except PermissionError as exc:
        logger.error(
            "Permission denied deleting %s (%s). Stop the backend server if running, "
            "or re-run with sudo if Docker created it as root.",
            dir_path,
            exc,
        )
        return False


def reset_sqlite_db() -> bool:
    sqlite_files = [
        SQLITE_DB_PATH,
        SQLITE_DB_PATH.with_name(f"{SQLITE_DB_PATH.name}-wal"),
        SQLITE_DB_PATH.with_name(f"{SQLITE_DB_PATH.name}-shm"),
    ]
    all_ok = True
    for db_file in sqlite_files:
        if db_file.exists():
            deleted = delete_file_if_exists(db_file)
            if not deleted:
                all_ok = False
    return all_ok


def reset_chroma_db() -> bool:
    lock_file = CHROMA_DIR.parent / f".{CHROMA_DIR.name}.lock"
    all_ok = True

    if CHROMA_DIR.exists():
        deleted_dir = delete_directory_if_exists(CHROMA_DIR)
        if not deleted_dir:
            all_ok = False

    if lock_file.exists():
        deleted_lock = delete_file_if_exists(lock_file)
        if not deleted_lock:
            all_ok = False

    return all_ok


def main(include_chroma: bool = False) -> None:
    sqlite_ok = reset_sqlite_db()
    chroma_ok = True

    if include_chroma:
        chroma_ok = reset_chroma_db()
        if chroma_ok:
            logger.info("Run 'uv run python App-Backend/scripts/ingest_all.py' to rebuild ChromaDB.")

    if not sqlite_ok or not chroma_ok:
        sys.exit(1)

    logger.info("Database reset complete.")


if __name__ == "__main__":
    should_reset_chroma = False
    for arg in sys.argv[1:]:
        if arg == "--include-chroma" or arg == "--all":
            should_reset_chroma = True
    main(include_chroma=should_reset_chroma)
