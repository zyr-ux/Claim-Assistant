import json
from pathlib import Path

from pypdf import PdfReader

from claim_assistant.config.settings import DATA_DIR, METADATA_DIR
from claim_assistant.schemas.documents import IngestionReport, RawDocument

_LAST_REPORT = IngestionReport()


def get_ingestion_report() -> IngestionReport:
    return _LAST_REPORT


def _read_pdf_text(file_path: Path) -> str:
    reader = PdfReader(str(file_path))
    pages: list[str] = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            pages.append(page_text)
    return "\n".join(pages)


def _read_text_file(file_path: Path) -> str:
    return file_path.read_text(encoding="utf-8")


def load_documents(
    data_dir: Path | None = None,
    metadata_path: Path | None = None,
) -> tuple[list[RawDocument], IngestionReport]:
    global _LAST_REPORT
    base_data = data_dir
    if base_data is None:
        base_data = DATA_DIR
    meta_file = metadata_path
    if meta_file is None:
        meta_file = METADATA_DIR / "document_metadata.json"

    report = IngestionReport()
    with meta_file.open("r", encoding="utf-8") as file:
        entries = json.load(file)

    documents: list[RawDocument] = []
    for entry in entries:
        report.total_files_scanned += 1
        doc_id = str(entry.get("document_id", ""))
        rel_path = entry.get("file_pdf") or entry.get("file_txt_mirror")
        if not rel_path:
            report.rejected_documents += 1
            report.errors.append(f"{doc_id}: missing file path")
            continue

        file_path = base_data / str(rel_path)
        if not file_path.exists():
            fallback_rel = entry.get("file_txt_mirror")
            if fallback_rel and (base_data / str(fallback_rel)).exists():
                file_path = base_data / str(fallback_rel)
            else:
                report.rejected_documents += 1
                report.errors.append(f"{doc_id}: file not found at {file_path}")
                continue

        try:
            suffix = file_path.suffix.lower()
            if suffix == ".pdf":
                text = _read_pdf_text(file_path)
            else:
                text = _read_text_file(file_path)
        except Exception as exc:
            report.rejected_documents += 1
            report.errors.append(f"{doc_id}: unreadable file ({exc})")
            continue

        if not text.strip():
            report.rejected_documents += 1
            report.errors.append(f"{doc_id}: empty file")
            continue

        metadata: dict[str, str | int | None] = {
            "document_id": doc_id,
            "source_type": entry.get("source_type"),
            "title": entry.get("title"),
            "effective_date": entry.get("effective_date"),
            "created_date": entry.get("created_date"),
            "version": entry.get("version"),
            "department": entry.get("department"),
            "access_level": entry.get("access_level"),
        }
        documents.append(RawDocument(document_id=doc_id, text=text, metadata=metadata))
        report.loaded_documents += 1

    _LAST_REPORT = report
    return documents, report
