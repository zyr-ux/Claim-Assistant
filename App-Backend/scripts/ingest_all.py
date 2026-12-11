from knowledge_hub.config.logging_config import get_logger
from knowledge_hub.ingestion.chunking import chunk_documents
from knowledge_hub.ingestion.indexer import index_documents
from knowledge_hub.ingestion.loaders import load_documents
from knowledge_hub.ingestion.metadata import validate_metadata
from knowledge_hub.ingestion.normalizer import normalise_documents

logger = get_logger(__name__)


def main() -> None:
    raw_docs, report = load_documents()
    normalised_docs = normalise_documents(raw_docs)
    valid_docs, validation_errors = validate_metadata(normalised_docs)

    chunks = chunk_documents(valid_docs)
    indexed_count = index_documents(chunks)

    logger.info(
        "Ingestion complete: scanned=%s loaded=%s valid=%s chunks=%s errors=%s",
        report.total_files_scanned,
        report.loaded_documents,
        len(valid_docs),
        indexed_count,
        len(report.errors) + len(validation_errors),
    )
    for err in report.errors:
        logger.warning("Load error: %s", err)
    for err in validation_errors:
        logger.warning("Validation error: %s", err)


if __name__ == "__main__":
    main()
