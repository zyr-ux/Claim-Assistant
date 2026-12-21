import sys

from claim_assistant.config.database import get_chroma_collection
from claim_assistant.config.logging_config import get_logger
from claim_assistant.ingestion.chunking import chunk_documents
from claim_assistant.ingestion.indexer import index_documents
from claim_assistant.ingestion.loaders import load_documents
from claim_assistant.ingestion.metadata import validate_metadata
from claim_assistant.ingestion.normalizer import normalise_documents
from claim_assistant.repositories.claims_repository import load_all_claims
from claim_assistant.schemas.documents import RawDocument

logger = get_logger(__name__)


def load_seed_claims_as_docs() -> list[RawDocument]:
    claims = load_all_claims()
    docs: list[RawDocument] = []
    for claim_record in claims:
        claim = claim_record.model_dump()
        claim_id = str(claim.get("claim_id", "unknown"))
        policy_number = str(claim.get("policy_number", "unknown"))
        lines = [
            f"Claim ID: {claim_id}",
            f"Policy Number: {policy_number}",
            f"Incident Date: {claim.get('incident_date', '')}",
            f"Claim Status: {claim.get('claim_status', '')}",
            f"Vehicle Type: {claim.get('vehicle_type', '')}",
            f"Damage Type: {claim.get('damage_type', '')}",
            f"Severity: {claim.get('severity', '')}",
            f"Reported Description: {claim.get('reported_description', '')}",
            f"Estimated Damage Amount: {claim.get('estimated_damage_amount', '')}",
            f"Assigned Team: {claim.get('assigned_team', '')}",
            f"Evidence Present: {', '.join(claim.get('evidence_present', []))}",
            f"Evidence Missing: {', '.join(claim.get('evidence_missing', []))}",
        ]
        docs.append(
            RawDocument(
                document_id=claim_id,
                text="\n".join(lines),
                metadata={
                    "document_id": claim_id,
                    "source_type": "historical_claim",
                    "title": f"Claim {claim_id} ({policy_number})",
                    "access_level": "claims_officer",
                    "version": "1.0",
                    "department": "claims",
                },
            )
        )
    return docs


def main(if_empty: bool = False) -> None:
    if if_empty:
        collection = get_chroma_collection()
        existing_count = collection.count()
        if existing_count > 0:
            logger.info("Chroma collection already has %s chunks; skipping ingestion.", existing_count)
            return

    raw_docs, report = load_documents()
    raw_docs.extend(load_seed_claims_as_docs())
    normalised_docs = normalise_documents(raw_docs)
    valid_docs, validation_errors = validate_metadata(normalised_docs)

    chunks = chunk_documents(valid_docs)
    indexed_count = index_documents(chunks, reset=True)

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
    only_if_empty = "--if-empty" in sys.argv
    main(if_empty=only_if_empty)
