import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[3]
ROOT_DIR = BASE_DIR.parent
load_dotenv(ROOT_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
METADATA_DIR = DATA_DIR / "metadata"
SEED_DATA_DIR = DATA_DIR / "seed_data"
EVALUATION_DATA_DIR = DATA_DIR / "evaluation"
STORAGE_DIR = BASE_DIR / "storage"
CHROMA_DIR = DATA_DIR / "chroma"
SQLITE_DB_PATH = STORAGE_DIR / "claim_assistant.db"

CHROMA_COLLECTION_NAME = "claim_assistant_knowledge_base"
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001")
GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
