import re

from claim_assistant.schemas.documents import RawDocument


def normalise_text(text: str) -> str:
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def normalise_documents(documents: list[RawDocument]) -> list[RawDocument]:
    normalised: list[RawDocument] = []
    for doc in documents:
        normalised.append(
            RawDocument(
                document_id=doc.document_id,
                text=normalise_text(doc.text),
                metadata=doc.metadata,
            )
        )
    return normalised
