from langchain_text_splitters import RecursiveCharacterTextSplitter

from claim_assistant.schemas.documents import DocumentChunk, RawDocument


def chunk_documents(
    documents: list[RawDocument],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[DocumentChunk] = []
    for doc in documents:
        pieces = splitter.split_text(doc.text)
        clean_meta: dict[str, str | int] = {}
        for key, value in doc.metadata.items():
            if value is not None:
                clean_meta[key] = value

        for index, piece in enumerate(pieces):
            chunk_id = f"{doc.document_id}-chunk-{index}"
            chunk_meta = dict(clean_meta)
            chunk_meta["chunk_index"] = index
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=doc.document_id,
                    text=piece,
                    metadata=chunk_meta,
                )
            )
    return chunks
