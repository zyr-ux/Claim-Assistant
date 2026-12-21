from datetime import date

from claim_assistant.schemas.documents import RawDocument

REQUIRED_METADATA_FIELDS = [
    "document_id",
    "source_type",
    "title",
    "version",
    "department",
    "access_level",
]


def _is_valid_iso_date(value: str) -> bool:
    try:
        date.fromisoformat(value)
        return True
    except ValueError:
        return False


def validate_metadata(documents: list[RawDocument]) -> tuple[list[RawDocument], list[str]]:
    valid_docs: list[RawDocument] = []
    errors: list[str] = []

    for doc in documents:
        missing: list[str] = []
        for field in REQUIRED_METADATA_FIELDS:
            val = doc.metadata.get(field)
            if val is None or str(val).strip() == "":
                missing.append(field)

        if missing:
            errors.append(f"{doc.document_id}: missing required metadata {missing}")
            continue

        for date_field in ("effective_date", "created_date"):
            date_val = doc.metadata.get(date_field)
            if date_val is not None and str(date_val).strip() != "":
                if not _is_valid_iso_date(str(date_val)):
                    errors.append(f"{doc.document_id}: invalid ISO {date_field} '{date_val}'")
                    break
        else:
            valid_docs.append(doc)

    return valid_docs, errors
