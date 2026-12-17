import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[2]
ROOT_DIR = BASE_DIR.parent
load_dotenv(ROOT_DIR / ".env")

API_BASE_URL = os.getenv("KNOWLEDGEHUB_API_URL", "http://127.0.0.1:8123").rstrip("/")
TOP_K = int(os.getenv("KNOWLEDGEHUB_TOP_K", "5"))
STORAGE_DIR = BASE_DIR / "storage"
UI_DB_PATH = STORAGE_DIR / "ui_threads.db"

ROLE_LABELS = {
    "claims_officer": "Claims Officer",
    "claims_reviewer": "Claims Reviewer",
}

ROLE_ACCESS_LEVELS = {
    "claims_officer": ["shared", "claims_officer", "officer"],
    "claims_reviewer": ["shared", "claims_officer", "claims_reviewer", "officer", "reviewer"],
}

SOURCE_TYPES = ["policy", "sop", "historical_claim"]
